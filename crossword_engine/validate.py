"""Assignment-format checks plus strict input-shape errors."""

from __future__ import annotations

import re
from datetime import date

from .grid import SIZE, _runs
TOPICS = {"sports", "entertainment", "current_affairs", "other"}
LIMIT = {"sports_fan": 3, "entertainment_fan": 4, "current_affairs_fan": 6}


def check(puzzle: dict) -> list[str]:
    errors = []
    try:
        grid = puzzle["grid"]
        if len(grid) != SIZE or any(not isinstance(row, str) or not re.fullmatch(r"[A-Z#]{9}", row) for row in grid):
            return ["grid must be 9 strings of 9 characters, A-Z or #"]
        runs = _runs(grid)
        words = puzzle["words"]
        by_id = {w["id"]: w for w in words}
        if len(words) != 8 or len(by_id) != 8:
            errors.append("need exactly 8 words with unique ids")
        if len({w["answer"] for w in words}) != len(words):
            errors.append("duplicate answer")
        listed = {word_id: (w["direction"], w["row"], w["col"], w["answer"])
                  for word_id, w in by_id.items()}
        for word_id in runs.keys() | listed.keys():
            if runs.get(word_id) != listed.get(word_id):
                errors.append(f"{word_id}: grid has {runs.get(word_id)}, words has {listed.get(word_id)}")
        cells = {(r, c) for r in range(SIZE) for c in range(SIZE) if grid[r][c] != "#"}
        seen, todo = set(), list(cells)[:1]
        while todo:
            r, c = todo.pop()
            if (r, c) in seen or (r, c) not in cells:
                continue
            seen.add((r, c))
            todo += [(r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)]
        if seen != cells:
            errors.append("words are not all connected")
        date.fromisoformat(puzzle["news_date"])
        if not puzzle["puzzle_id"]:
            errors.append("puzzle_id is empty")
        for word_id, word in by_id.items():
            answer = word["answer"]
            if not re.fullmatch(r"[A-Z]{3,9}", answer):
                errors.append(f"{word_id}: answer must be 3-9 A-Z letters")
            if word["topic"] not in TOPICS:
                errors.append(f"{word_id}: unknown topic")
            if answer.lower() in re.sub(r"[^a-z]", "", word["clue"].lower()):
                errors.append(f"{word_id}: clue contains the answer")
            source = word["source"]
            if not source["url"].startswith("http"):
                errors.append(f"{word_id}: bad source url")
            if source["published_date"] != puzzle["news_date"]:
                errors.append(f"{word_id}: source is not from news_date")
        plays = puzzle["plays"]
        if sorted(x["persona"] for x in plays) != sorted(LIMIT):
            errors.append("need one play per persona")
        for play in plays:
            who = play["persona"]
            if who not in LIMIT:
                continue
            limit = LIMIT[who]
            streak, solved = 0, set()
            for attempt in play["attempts"]:
                word_id = attempt["word"]
                if word_id not in by_id:
                    errors.append(f"{who}: unknown word {word_id}")
                    continue
                if streak >= limit:
                    errors.append(f"{who}: kept playing after giving up")
                    break
                if attempt["guess"] == by_id[word_id]["answer"]:
                    solved.add(word_id)
                    streak = 0
                else:
                    streak += 1
            if play["gave_up"] != (streak >= limit):
                errors.append(f"{who}: gave_up does not match attempts")
            if play["words_solved"] != len(solved):
                errors.append(f"{who}: words_solved should be {len(solved)}")
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        return [f"bad format: {type(exc).__name__}: {exc}"]
    return errors
