"""Five-round autonomous training and three-date held-out evaluation."""

from __future__ import annotations

import json
import re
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
    return {"clue_detail": {topic: 2 for topic in ("sports", "entertainment", "current_affairs")},
            "body_answer_target": 2}


def score(plays: list[dict]) -> int:
    return sum(max(5 - p["words_solved"], p["words_solved"] - 6, 0) for p in plays)


def update_state(state: dict, puzzle: dict) -> tuple[dict, list[str]]:
    """Use gameplay outcomes, never the next day's news or held-out results."""
    new = json.loads(json.dumps(state))
    votes = {topic: 0 for topic in new["clue_detail"]}
    too_easy = too_hard = 0
    for play_result in puzzle["plays"]:
        n = play_result["words_solved"]
        topic = PERSONAS[play_result["persona"]][0]
        if n < 5:
            votes[topic] += 1
            too_hard += 1
        elif n > 6:
            votes[topic] -= 1
            too_easy += 1
    changes = []
    for topic, value in new["clue_detail"].items():
        proposed = max(0, min(4, value + (1 if votes[topic] > 0 else -1 if votes[topic] < 0 else 0)))
        if proposed != value:
            new["clue_detail"][topic] = proposed
            changes.append(f"{topic} clue detail {value} -> {proposed} (persona target signal {votes[topic]:+d})")
    old_target = new["body_answer_target"]
    new_target = max(0, min(4, old_target + (1 if too_easy > too_hard else -1 if too_hard > too_easy else 0)))
    if new_target != old_target:
        new["body_answer_target"] = new_target
        changes.append(f"body-only answer target {old_target} -> {new_target}")
    if not changes:
        changes.append("No change: all personas met target or detail limits were reached")
    return new, changes


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _one_page(training: list[dict], final: list[dict], model: str) -> str:
    start = sum(item["target_gap"] for item in training[:2])
    end = sum(item["target_gap"] for item in training[-2:])
    verdict = "improved" if end < start else "worsened" if end > start else "was unchanged"
    rows = [f"| {x['round']} | {x['date']} | " + " / ".join(str(x["solved"][p]) for p in PERSONAS) +
            f" | {x['body_only_answers']} | {x['target_gap']} |" for x in training]
    final_rows = [f"| {x['date']} | " + " / ".join(str(x["solved"][p]) for p in PERSONAS) +
                  f" | {x['body_only_answers']} | {x['target_gap']} |" for x in final]
    return f"""# Technical explanation (one page)

**Design.** The Hindu RSS provides dated article links and headlines; article pages supply full text when available. Snapshots freeze each day's input. Groq `{model}` proposes source-grounded short answers and clues. A deterministic backtracking placer constructs the 9×9 grid, and a validator checks every run, crossing, source date, clue, and play record.

**Learning.** Three frozen personas receive the same blank puzzle. A fixed extractive reader scans full articles only for the persona's topic and passes relevant sentences to the guess model; other topics supply headlines only. Guesses go to a deterministic referee with consecutive miss limits of 3, 4, and 6. After each training round, the creator adjusts clue detail and its target for answers absent from headlines based on solved totals. No prompts, player code, or settings are edited by hand between rounds. Target gap is total distance outside 5–6; lower is better.

| Round | Date | Sports / Entertainment / Current affairs solved | Body-only answers | Target gap |
|---|---|---|---:|---:|
{chr(10).join(rows)}

The target gap across the last two training rounds {verdict} compared with the first two ({start} to {end}). This is a small, noisy sample, not evidence of statistical generalization.

| Unseen date | Sports / Entertainment / Current affairs solved | Body-only answers | Target gap |
|---|---|---:|---:|
{chr(10).join(final_rows)}

**Rejected approaches.** Free-form LLM grid drawing was rejected because it can create invalid extra runs. Self-editing code and prompts were rejected because changes would be difficult to attribute and reproduce. The creator instead updates a small, logged parameter set.

**Limits.** The simulated player makes one model pass over the clues, rather than exploring and revising like a person. Article access can fail, reducing the number of usable stories. News-source publication dates and clues should be spot-checked before submission. Puzzle difficulty also depends on the chosen model and the news of each day.
"""


def run_all(root: Path, dates: list[str], *, model: str | None = None, fetch: bool = True,
            resume_dir: Path | None = None) -> Path:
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
    run_dir = resume_dir or root / "data" / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    if resume_dir:
        if not run_dir.is_dir():
            raise FileNotFoundError(run_dir)
        first_line = (run_dir / "improvement_log.md").read_text(encoding="utf-8").splitlines()[2]
        if first_line != f"Model: {llm.model}":
            raise ValueError("Resume model does not match the saved run")
        config_file = run_dir / "run_config.json"
        if config_file.exists() and json.loads(config_file.read_text(encoding="utf-8")) != {
            "dates": dates, "model": llm.model
        }:
            raise ValueError("Resume dates or model do not match the saved run")
    else:
        if run_dir.exists():
            raise FileExistsError(run_dir)
        run_dir.mkdir(parents=True)
        _write_json(run_dir / "run_config.json", {"dates": dates, "model": llm.model})
    training, final = [], []
    log_lines = ["# Automatic improvement log", "", f"Model: {llm.model}", ""]
    for index, day in enumerate(dates):
        phase = "training" if index < 5 else "final"
        puzzle_id = f"round-{index + 1}" if index < 5 else f"final-{index - 4}"
        print(f"{phase} {puzzle_id}: {day}", flush=True)
        puzzle_file = run_dir / phase / f"{puzzle_id}.json"
        if resume_dir and puzzle_file.exists():
            puzzle = json.loads(puzzle_file.read_text(encoding="utf-8"))
            if puzzle["news_date"] != day or puzzle["puzzle_id"] != puzzle_id:
                raise ValueError(f"Saved puzzle does not match requested date: {puzzle_file}")
            print(f"  reused saved {puzzle_id}", flush=True)
        else:
            candidate_file = run_dir / "candidates" / f"{day}.json"
            if resume_dir and candidate_file.exists():
                candidates = json.loads(candidate_file.read_text(encoding="utf-8"))
            else:
                candidates = generate_candidates(news[day], state, llm)
                _write_json(candidate_file, candidates)
            if len(candidates) < 8:
                raise RuntimeError(f"Only {len(candidates)} grounded candidates for {day}")
            grid = words = None
            for body_target in range(state["body_answer_target"], -1, -1):
                for body_cap, attempts in ((body_target + 1, 2), (None, 1)):
                    for seed in range(attempts):
                        try:
                            grid, words = construct(candidates, seconds=25, seed=seed + index * 100,
                                                    min_body=body_target, max_body=body_cap)
                            break
                        except ValueError:
                            continue
                    if grid is not None:
                        break
                if grid is not None:
                    break
            if grid is None:
                raise RuntimeError(f"Could not build a valid grid for {day}; see saved candidates")
            puzzle = {"puzzle_id": puzzle_id, "news_date": day, "grid": grid, "words": words, "plays": []}
            puzzle["plays"] = play(puzzle, news[day], llm)
        errors = check(puzzle)
        if errors:
            raise RuntimeError(f"Internal validation failed for {day}: {errors}")
        if not puzzle_file.exists():
            _write_json(puzzle_file, puzzle)
        result = {"round": index + 1, "date": day,
                  "solved": {p["persona"]: p["words_solved"] for p in puzzle["plays"]},
                  "target_gap": score(puzzle["plays"]),
                  "body_only_answers": sum(not re.search(r"(?<![A-Za-z])" + re.escape(w["answer"]) +
                                                          r"(?![A-Za-z])", w["source"]["title"], re.I)
                                           for w in puzzle["words"])}
        if index < 5:
            state, changes = update_state(state, puzzle)
            result["changes"] = changes
            result["creator_state_after"] = json.loads(json.dumps(state))
            training.append(result)
            log_lines += [f"## Round {index + 1} — {day}",
                          "Solved: " + ", ".join(f"{who} {n}/8" for who, n in result["solved"].items()),
                          f"Answers absent from headlines: {result['body_only_answers']}/8",
                          f"Target gap: {result['target_gap']}",
                          "Creator changes: " + "; ".join(changes), ""]
            _write_json(run_dir / "creator_state.json", state)
            (run_dir / "improvement_log.md").write_text("\n".join(log_lines))
        else:
            final.append(result)
    _write_json(run_dir / "results.json", {"training": training, "final": final,
                                            "training_dates": dates[:5], "unseen_dates": dates[5:],
                                            "groq_requests": llm.request_count})
    (run_dir / "one_page.md").write_text(_one_page(training, final, llm.model), encoding="utf-8")
    return run_dir
