"""Deterministic 9x9 crossword construction and numbering."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass

SIZE = 9


@dataclass(frozen=True)
class Placement:
    index: int
    row: int
    col: int
    direction: str

    def cells(self, answer: str):
        dr, dc = (0, 1) if self.direction == "across" else (1, 0)
        return [(self.row + i * dr, self.col + i * dc) for i in range(len(answer))]


def _runs(grid: list[str]):
    runs = {}
    number = 0
    def at(r, c):
        return grid[r][c] if 0 <= r < SIZE and 0 <= c < SIZE else "#"
    for r in range(SIZE):
        for c in range(SIZE):
            if at(r, c) == "#":
                continue
            starts = []
            for direction, dr, dc in (("across", 0, 1), ("down", 1, 0)):
                if at(r - dr, c - dc) == "#" and at(r + dr, c + dc) != "#":
                    letters = ""
                    rr, cc = r, c
                    while at(rr, cc) != "#":
                        letters += at(rr, cc)
                        rr += dr
                        cc += dc
                    starts.append((direction, letters))
            if starts:
                number += 1
                for direction, letters in starts:
                    runs[f"{number}{direction[0].upper()}"] = (direction, r + 1, c + 1, letters)
    return runs


def _make_grid(placements: list[Placement], candidates: list[dict]) -> list[str]:
    grid = [["#"] * SIZE for _ in range(SIZE)]
    for p in placements:
        for (r, c), letter in zip(p.cells(candidates[p.index]["answer"]), candidates[p.index]["answer"]):
            grid[r][c] = letter
    return ["".join(row) for row in grid]


def _can_place(p: Placement, answer: str, grid: list[str], placements: list[Placement], candidates: list[dict]) -> bool:
    cells = p.cells(answer)
    if any(not (0 <= r < SIZE and 0 <= c < SIZE) for r, c in cells):
        return False
    dr, dc = (0, 1) if p.direction == "across" else (1, 0)
    before = (p.row - dr, p.col - dc)
    after = (p.row + len(answer) * dr, p.col + len(answer) * dc)
    for r, c in (before, after):
        if 0 <= r < SIZE and 0 <= c < SIZE and grid[r][c] != "#":
            return False
    occupied = {}
    for old in placements:
        for cell in old.cells(candidates[old.index]["answer"]):
            occupied.setdefault(cell, set()).add(old.direction)
    crosses = 0
    fresh = 0
    for (r, c), letter in zip(cells, answer):
        if grid[r][c] != "#":
            if grid[r][c] != letter or p.direction in occupied.get((r, c), set()):
                return False
            crosses += 1
        else:
            fresh += 1
            neighbors = ((r - 1, c), (r + 1, c)) if p.direction == "across" else ((r, c - 1), (r, c + 1))
            if any(0 <= rr < SIZE and 0 <= cc < SIZE and grid[rr][cc] != "#" for rr, cc in neighbors):
                return False
    return fresh > 0 and (not placements or crosses > 0)


def construct(candidates: list[dict], *, seconds: float = 30, seed: int = 0,
              min_body: int = 0, max_body: int | None = None) -> tuple[list[str], list[dict]]:
    """Choose eight candidates and return a fully numbered grid and word list."""
    pool = [c for c in candidates if 3 <= len(c.get("answer", "")) <= SIZE and c["answer"].isalpha() and c["answer"].isupper()]
    if len(pool) < 8:
        raise ValueError("Need at least eight eligible answer candidates")
    rng = random.Random(seed)
    rng.shuffle(pool)
    pool.sort(key=lambda c: abs(len(c["answer"]) - 5))
    by_topic = {topic: [c for c in pool if c["topic"] == topic]
                for topic in ("sports", "entertainment", "current_affairs")}
    selected = []
    for topic in by_topic:
        headline = [c for c in by_topic[topic] if c.get("in_headline", True)]
        body = [c for c in by_topic[topic] if not c.get("in_headline", True)]
        selected.extend(headline[:6] + body[:6])
    selected_answers = {c["answer"] for c in selected}
    selected.extend(c for c in pool if c["answer"] not in selected_answers)
    pool = selected[:min(45, len(selected))]
    quotas = {topic: min(2, sum(c["topic"] == topic for c in pool)) for topic in by_topic}
    body_quota = min(min_body, sum(not c.get("in_headline", True) for c in pool))
    headline_count = sum(c.get("in_headline", True) for c in pool)
    body_cap = 8 if max_body is None else max(max_body, 8 - headline_count)
    deadline = time.monotonic() + seconds
    visited = set()

    def options(grid, placed, used):
        if not placed:
            starters = []
            for topic in by_topic:
                starters.extend(i for i, c in enumerate(pool) if c["topic"] == topic) 
            for i in starters[:min(len(starters), 45)]:
                n = len(pool[i]["answer"])
                for direction in ("across", "down"):
                    if direction == "across":
                        for row in (3, 4, 5):
                            yield Placement(i, row, (SIZE - n) // 2, direction)
                    else:
                        for col in (3, 4, 5):
                            yield Placement(i, (SIZE - n) // 2, col, direction)
            return
        occupancy = []
        for r in range(SIZE):
            for c in range(SIZE):
                if grid[r][c] != "#":
                    occupancy.append((r, c, grid[r][c]))
        choices = []
        for i, candidate in enumerate(pool):
            if i in used or candidate["answer"] in {pool[j]["answer"] for j in used}:
                continue
            answer = candidate["answer"]
            for direction in ("across", "down"):
                dr, dc = (0, 1) if direction == "across" else (1, 0)
                for r, c, letter in occupancy:
                    for offset, char in enumerate(answer):
                        if char == letter:
                            p = Placement(i, r - offset * dr, c - offset * dc, direction)
                            if _can_place(p, answer, grid, placed, pool):
                                choices.append(p)
        rng.shuffle(choices)
        choices.sort(key=lambda p: -sum(grid[r][c] != "#" for r, c in p.cells(pool[p.index]["answer"])))
        yield from choices[:120]

    def search(placed, used):
        if time.monotonic() >= deadline:
            return None
        grid = _make_grid(placed, pool)
        topic_counts = {topic: sum(pool[p.index]["topic"] == topic for p in placed) for topic in quotas}
        if sum(max(0, quotas[topic] - topic_counts[topic]) for topic in quotas) > 8 - len(placed):
            return None
        body_count = sum(not pool[p.index].get("in_headline", True) for p in placed)
        if body_count > body_cap or body_quota - body_count > 8 - len(placed):
            return None
        if len(placed) == 8:
            runs = _runs(grid)
            expected = {(p.direction, p.row + 1, p.col + 1, pool[p.index]["answer"]) for p in placed}
            return placed if len(runs) == 8 and set(runs.values()) == expected else None
        signature = (tuple(grid), tuple(sorted(used)))
        if signature in visited:
            return None
        visited.add(signature)
        choices = list(options(grid, placed, used))
        choices.sort(key=lambda p: (
            topic_counts.get(pool[p.index]["topic"], 0) >= quotas.get(pool[p.index]["topic"], 0),
            (pool[p.index].get("in_headline", True) if body_count < body_quota
             else not pool[p.index].get("in_headline", True))))
        for p in choices:
            answer = pool[p.index]["answer"]
            if not _can_place(p, answer, grid, placed, pool):
                continue
            result = search(placed + [p], used | {p.index})
            if result is not None:
                return result
        return None

    result = search([], set())
    if result is None:
        raise ValueError(f"Could not construct eight connected words in {seconds:g}s; provide more short varied candidates")
    grid = _make_grid(result, pool)
    indexed = {(p.direction, p.row + 1, p.col + 1, pool[p.index]["answer"]): pool[p.index] for p in result}
    words = []
    for word_id, (direction, row, col, answer) in _runs(grid).items():
        candidate = indexed[(direction, row, col, answer)]
        words.append({"id": word_id, "direction": direction, "row": row, "col": col,
                      "answer": answer, "clue": candidate["clue"], "topic": candidate["topic"],
                      "source": candidate["source"]})
    return grid, words
