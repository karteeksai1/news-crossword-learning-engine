"""Five-round autonomous training and three-date held-out evaluation."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from .creator import generate_candidates
from .grid import construct
from .llm import Groq
from .news import collect, load
from .player import PERSONAS, play
from .validate import check


def default_dates() -> list[str]:
    yesterday = datetime.now(ZoneInfo("Asia/Kolkata")).date() - timedelta(days=1)
    return [(yesterday - timedelta(days=7 - i)).isoformat() for i in range(8)]


def initial_state() -> dict:
    return {"clue_detail": {topic: 2 for topic in ("sports", "entertainment", "current_affairs")}}


def score(plays: list[dict]) -> int:
    return sum(max(5 - p["words_solved"], p["words_solved"] - 6, 0) for p in plays)


def update_state(state: dict, puzzle: dict) -> tuple[dict, list[str]]:
    """Use gameplay outcomes, never the next day's news or held-out results."""
    new = json.loads(json.dumps(state))
    topics = {w["id"]: w["topic"] for w in puzzle["words"]}
    votes = defaultdict(int)
    for play_result in puzzle["plays"]:
        n = play_result["words_solved"]
        if 5 <= n <= 6:
            continue
        correct = {a["word"] for a in play_result["attempts"]
                   if a["word"] in topics and a["guess"] == next(w["answer"] for w in puzzle["words"] if w["id"] == a["word"])}
        for word in puzzle["words"]:
            topic = word["topic"]
            if topic not in new["clue_detail"]:
                continue
            if n < 5 and word["id"] not in correct:
                votes[topic] += 1
            elif n > 6 and word["id"] in correct:
                votes[topic] -= 1
    changes = []
    for topic, value in new["clue_detail"].items():
        proposed = max(0, min(4, value + (1 if votes[topic] > 0 else -1 if votes[topic] < 0 else 0)))
        if proposed != value:
            new["clue_detail"][topic] = proposed
            changes.append(f"{topic} clue detail {value} -> {proposed} (gameplay vote {votes[topic]:+d})")
    if not changes:
        changes.append("No change: results met target or opposing signals canceled")
    return new, changes


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _one_page(training: list[dict], final: list[dict], model: str) -> str:
    start = sum(item["target_gap"] for item in training[:2])
    end = sum(item["target_gap"] for item in training[-2:])
    verdict = "improved" if end < start else "did not improve by this measure" if end > start else "was unchanged by this measure"
    rows = [f"| {x['round']} | {x['date']} | " + " / ".join(str(x["solved"][p]) for p in PERSONAS) + f" | {x['target_gap']} |" for x in training]
    final_rows = [f"| {x['date']} | " + " / ".join(str(x["solved"][p]) for p in PERSONAS) + f" | {x['target_gap']} |" for x in final]
    return f"""# Technical explanation (one page)

**Design.** The Hindu RSS provides dated article links and headlines; article pages supply full text when available. Snapshots freeze each day's input. Groq `{model}` proposes source-grounded short answers and clues. A deterministic backtracking placer constructs the 9×9 grid, and a validator checks every run, crossing, source date, clue, and play record.

**Learning.** Three frozen personas receive the same blank puzzle. Each receives full text only for its topic and headlines elsewhere. Their guesses go to a deterministic referee with consecutive miss limits of 3, 4, and 6. After each training round, the creator adjusts per-topic clue detail from missed and solved words when a persona falls outside 5–6. No prompts, player code, or settings are edited by hand between rounds. Target gap is total distance outside 5–6; lower is better.

| Round | Date | Sports / Entertainment / Current affairs solved | Target gap |
|---|---|---|---:|
{chr(10).join(rows)}

The last two training rounds {verdict} compared with the first two (gap {start} to {end}). This is a small, noisy sample, not evidence of statistical generalization.

| Unseen date | Sports / Entertainment / Current affairs solved | Target gap |
|---|---|---:|
{chr(10).join(final_rows)}

**Rejected approaches.** Free-form LLM grid drawing was rejected because it can create invalid extra runs. Self-editing code and prompts were rejected because changes would be difficult to attribute and reproduce. The creator instead updates a small, logged parameter set.

**Limits.** The simulated player makes one model pass over the clues, rather than exploring and revising like a person. Article access can fail; some saved snapshots have headlines only. News-source publication dates and clues should be spot-checked before submission. Puzzle difficulty also depends on the chosen model and the news of each day.
"""


def run_all(root: Path, dates: list[str], *, model: str | None = None, fetch: bool = True) -> Path:
    if len(dates) != 8 or len(set(dates)) != 8 or dates != sorted(dates):
        raise ValueError("Supply eight distinct chronological dates: five training, then three unseen")
    for day in dates:
        datetime.fromisoformat(day)
    cache = root / "data" / "news"
    if fetch:
        counts = collect(dates, cache)
        print("News snapshots:", counts)
    # Check all data before incurring LLM cost or writing an incomplete run.
    news = {day: load(day, cache) for day in dates}
    llm = Groq(model)
    state = initial_state()
    run_dir = root / "data" / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    if run_dir.exists():
        raise FileExistsError(run_dir)
    run_dir.mkdir(parents=True)
    training, final = [], []
    log_lines = ["# Automatic improvement log", "", f"Model: {llm.model}", ""]
    for index, day in enumerate(dates):
        phase = "training" if index < 5 else "final"
        puzzle_id = f"round-{index + 1}" if index < 5 else f"final-{index - 4}"
        print(f"{phase} {puzzle_id}: {day}", flush=True)
        candidates = generate_candidates(news[day], state, llm)
        _write_json(run_dir / "candidates" / f"{day}.json", candidates)
        if len(candidates) < 8:
            raise RuntimeError(f"Only {len(candidates)} grounded candidates for {day}")
        grid = words = None
        for seed in range(3):
            try:
                grid, words = construct(candidates, seconds=45, seed=seed + index * 100)
                break
            except ValueError:
                continue
        if grid is None:
            raise RuntimeError(f"Could not build a valid grid for {day}; see saved candidates")
        puzzle = {"puzzle_id": puzzle_id, "news_date": day, "grid": grid, "words": words, "plays": []}
        puzzle["plays"] = play(puzzle, news[day], llm)
        errors = check(puzzle)
        if errors:
            raise RuntimeError(f"Internal validation failed for {day}: {errors}")
        _write_json(run_dir / ("training" if index < 5 else "final") / f"{puzzle_id}.json", puzzle)
        result = {"round": index + 1, "date": day,
                  "solved": {p["persona"]: p["words_solved"] for p in puzzle["plays"]},
                  "target_gap": score(puzzle["plays"])}
        if index < 5:
            state, changes = update_state(state, puzzle)
            result["changes"] = changes
            result["creator_state_after"] = json.loads(json.dumps(state))
            training.append(result)
            log_lines += [f"## Round {index + 1} — {day}",
                          "Solved: " + ", ".join(f"{who} {n}/8" for who, n in result["solved"].items()),
                          f"Target gap: {result['target_gap']}",
                          "Creator changes: " + "; ".join(changes), ""]
            _write_json(run_dir / "creator_state.json", state)
            (run_dir / "improvement_log.md").write_text("\n".join(log_lines))
        else:
            final.append(result)
    _write_json(run_dir / "results.json", {"training": training, "final": final,
                                            "training_dates": dates[:5], "unseen_dates": dates[5:]})
    (run_dir / "one_page.md").write_text(_one_page(training, final, llm.model), encoding="utf-8")
    return run_dir
