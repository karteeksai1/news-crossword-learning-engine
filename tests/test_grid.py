import json
import unittest
from pathlib import Path

from crossword_engine.grid import construct
from crossword_engine.validate import check


SAMPLE = json.loads((Path(__file__).parent / "sample_puzzle.json").read_text())


class GridTests(unittest.TestCase):
    def test_assignment_sample_passes(self):
        self.assertEqual(check(SAMPLE), [])

    def test_constructor_produces_exactly_eight_valid_runs(self):
        grid, words = construct(SAMPLE["words"], seconds=10, seed=4)
        puzzle = {"puzzle_id": "test", "news_date": SAMPLE["news_date"], "grid": grid,
                  "words": words,
                  "plays": [{"persona": name, "attempts": [], "gave_up": False, "words_solved": 0}
                            for name in ("sports_fan", "entertainment_fan", "current_affairs_fan")]}
        self.assertEqual(len(words), 8)
        self.assertEqual(check(puzzle), [])


if __name__ == "__main__":
    unittest.main()
