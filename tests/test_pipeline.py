import json
import re
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

from crossword_engine.pipeline import run_all
from crossword_engine.validate import check


SAMPLE = json.loads((Path(__file__).parent / "sample_puzzle.json").read_text())


class FakeModel:
    model = "fake-test-model"

    def __init__(self, model=None):
        self.request_count = 0

    def json(self, system, user, **kwargs):
        self.request_count += 1
        if "candidates" in system:
            records = json.loads(user.split("JSON data:\n", 1)[1])
            return {"candidates": [
                {"article_id": record["id"],
                 "answer": re.search(r"ANSWER=([A-Z]+)", record["article_excerpt"]).group(1),
                 "clue": "Reported event involving this news term"}
                for record in records]}
        return {"attempts": []}


class PipelineTests(unittest.TestCase):
    def test_five_automatic_updates_then_three_unseen_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "data" / "news"
            cache.mkdir(parents=True)
            dates = [(date(2026, 12, 20) + timedelta(days=i)).isoformat() for i in range(8)]
            for day in dates:
                articles = [{"title": w["source"]["title"], "url": w["source"]["url"],
                             "published_date": day, "topic": w["topic"],
                             "summary": "", "text": f"ANSWER={w['answer']} in a reported event."}
                            for w in SAMPLE["words"]]
                (cache / f"{day}.json").write_text(json.dumps(articles))
            with patch("crossword_engine.pipeline.Groq", FakeModel):
                output = run_all(root, dates, fetch=False)
            results = json.loads((output / "results.json").read_text())
            self.assertEqual(len(results["training"]), 5)
            self.assertEqual(len(results["final"]), 3)
            self.assertEqual(results["groq_requests"], 48)
            self.assertEqual(len(list((output / "final").glob("*.json"))), 3)
            self.assertEqual((output / "improvement_log.md").read_text().count("## Round"), 5)
            self.assertEqual(json.loads((output / "creator_state.json").read_text())["clue_detail"],
                             {"sports": 4, "entertainment": 4, "current_affairs": 4})
            for path in (output / "final").glob("*.json"):
                self.assertEqual(check(json.loads(path.read_text())), [])


if __name__ == "__main__":
    unittest.main()
