import json
import unittest
from pathlib import Path

from crossword_engine.pipeline import initial_state, update_state
from crossword_engine.player import PERSONAS, _article_note, play
from crossword_engine.news import clean_text
from crossword_engine.creator import generate_candidates
from crossword_engine.validate import check


SAMPLE = json.loads((Path(__file__).parent / "sample_puzzle.json").read_text())


class FakePlayerModel:
    def __init__(self):
        self.prompts = []

    def json(self, system, user, **kwargs):
        self.prompts.append((system, user))
        return {"attempts": []}


class FailingCombinedModel(FakePlayerModel):
    def json(self, system, user, **kwargs):
        self.prompts.append((system, user))
        if "attempts" in kwargs["schema"]["properties"]:
            raise RuntimeError("Failed to validate JSON")
        return {"guess": ""}


class OutOfOrderModel(FakePlayerModel):
    def json(self, system, user, **kwargs):
        self.prompts.append((system, user))
        return {"attempts": [{"word": w["id"], "guess": "" if i < 4 else w["answer"]}
                             for i, w in enumerate(SAMPLE["words"])]}


class EngineTests(unittest.TestCase):
    def test_player_sees_blank_grid_and_referee_enforces_limits(self):
        model = FakePlayerModel()
        puzzle = dict(SAMPLE)
        puzzle["plays"] = play(puzzle, [], model)
        self.assertEqual(check(puzzle), [])
        self.assertEqual([len(p["attempts"]) for p in puzzle["plays"]], [3, 4, 6])
        for _, user in model.prompts:
            self.assertNotIn('"answer":', user)
            self.assertNotIn("T#####W##", user)

    def test_creator_updates_from_play_results(self):
        puzzle = dict(SAMPLE)
        puzzle["plays"] = [{"persona": name, "attempts": [], "gave_up": False, "words_solved": 0}
                           for name in PERSONAS]
        state, changes = update_state(initial_state(), puzzle)
        self.assertEqual(state["clue_detail"], {"sports": 3, "entertainment": 3,
                                                "current_affairs": 3})
        self.assertEqual(len(changes), 4)
        self.assertEqual(state["body_answer_target"], 1)

    def test_player_falls_back_to_individual_clues(self):
        model = FailingCombinedModel()
        puzzle = dict(SAMPLE)
        puzzle["plays"] = play(puzzle, [], model)
        self.assertEqual(check(puzzle), [])
        self.assertEqual(len(model.prompts), 3)

    def test_player_tries_nonempty_guesses_before_blanks(self):
        puzzle = dict(SAMPLE)
        puzzle["plays"] = play(puzzle, [], OutOfOrderModel())
        self.assertEqual(check(puzzle), [])
        self.assertEqual([p["words_solved"] for p in puzzle["plays"]], [4, 4, 4])

    def test_article_reader_scans_full_text_for_relevant_sentence(self):
        text = ("Account subscription benefits alongside Premium Stories.\n"
                "A long unrelated introduction describes the venue and its history.\n"
                "The cricket captain won the deciding match with a final boundary.")
        note = _article_note(text, ["Cricket captain's deciding match"])
        self.assertIn("cricket captain", note)
        self.assertNotIn("subscription", note.lower())

    def test_news_cleaner_removes_page_furniture(self):
        cleaned = clean_text("Published - December 30, 2026 08:03 pm IST\n"
                             "A captain won the deciding cricket match.\n"
                             "Account subscription benefits alongside Premium Stories")
        self.assertEqual(cleaned, "A captain won the deciding cricket match.")

    def test_creator_can_choose_an_answer_absent_from_headline(self):
        class CandidateModel:
            def json(self, *args, **kwargs):
                return {"candidates": [{"article_id": 0, "answer": "RONALDO",
                                         "clue": "Striker who scored the late winner"}]}

        articles = [{"title": "Late winner seals a cup match", "text": "Ronaldo scored the late winner.",
                     "url": "https://example.com/news", "published_date": "2026-12-30", "topic": "sports"}]
        candidates = generate_candidates(articles, initial_state(), CandidateModel())
        self.assertTrue(any(c["answer"] == "RONALDO" and not c["in_headline"] for c in candidates))
        self.assertTrue(any(c["in_headline"] for c in candidates))


if __name__ == "__main__":
    unittest.main()
