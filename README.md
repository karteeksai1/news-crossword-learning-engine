# News crossword learning engine

A local Python project for the dubdub crossword assignment. It collects dated stories from [The Hindu](https://www.thehindu.com/), uses Groq to propose grounded crossword content and fixed player guesses, and uses deterministic code for grid construction, judging, learning updates, and validation.

## Setup

Requires Python 3.10+ and internet access. In a terminal:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
export GROQ_API_KEY='your-own-key-here'
```

The key is read from the environment or a local `.env` file. The `.env` file is ignored by Git. Do not commit the key or put it in a command pasted into a public log. You can set `GROQ_MODEL` to another model that supports Groq JSON object mode; the default is `openai/gpt-oss-20b`.
If using a file, copy `.env.example` to `.env`, put your key there in an editor, and run `chmod 600 .env`.

## Run

The official run is one command:

```sh
python -m crossword_engine run-all
```

It uses the eight calendar dates before today in India: five chronological training dates, then three unseen dates ending yesterday. It fetches/cache news, runs five creator updates, evaluates the final creator on three held-out dates, validates every puzzle, and writes a timestamped folder under `data/runs/`.

For the planned **January 3, 2027 submission**, run that command on January 3 (India time). Its training dates will be **December 26–30, 2026**. Its unseen final dates will be **December 31, January 1, and January 2**. Refresh the January 1 and January 2 snapshots after January 2 has ended:

```sh
python -m crossword_engine collect 2027-01-01 2027-01-02
python -m crossword_engine run-all --no-fetch
```

The second command runs all five learning rounds and all three final evaluations without edits or intervention between rounds. The final files are `final-1.json`, `final-2.json`, and `final-3.json`; `final-3.json` must have `news_date` `2027-01-02`.

Groq usage is paced against the account's per-minute token limit. The run records its API request count in `results.json` and stops promptly if the daily request limit is exhausted. Start the submission run with a fresh daily allowance; the base workload is about 65–70 requests, with extra calls possible for retries.

If the API stops a run, continue the saved folder with the same dates and model. Completed rounds and saved candidates are reused; the creator state is rebuilt from the saved round results. For example:

```sh
python -m crossword_engine run-all --dates 2026-12-26 2026-12-27 2026-12-28 2026-12-29 2026-12-30 2026-12-31 2027-01-01 2027-01-02 --no-fetch --model openai/gpt-oss-120b --resume data/runs/RUN_ID
```

The Hindu RSS feeds retain only a recent window and coverage varies by section. **Collect stories on each intended date** so all eight snapshots exist when you run the official command:

```sh
python -m crossword_engine collect 2026-12-31
```

You can choose eight cached dates explicitly. The final date should be the day before submission:

```sh
python -m crossword_engine run-all --dates DATE1 DATE2 DATE3 DATE4 DATE5 DATE6 DATE7 DATE8 --no-fetch
```

If a date has fewer than eight usable full-text articles, the program stops rather than substituting stories from another date. Saved snapshots live in `data/news/YYYY-MM-DD.json`. They include titles, URLs, RSS publication dates, and article text. These snapshots are local and excluded from Git.

## Outputs

The timestamped run folder contains:

- `training/round-1.json` through `round-5.json`
- `final/final-1.json` through `final-3.json` (the three files to submit)
- `improvement_log.md` with one code-written entry per training round
- `creator_state.json` and `results.json`
- `one_page.md`, generated from actual run results
- `candidates/`, useful for auditing grounding and grid failures

Validate all final files:

```sh
python check_puzzle.py data/runs/RUN_ID/final/*.json
python -m unittest discover -s tests -v
```

`check_puzzle.py` here is a compatibility reconstruction from the checker text supplied in the assignment conversation. Run the assignment's original checker on the final files if you receive that file. `tests/sample_puzzle.json` is the assignment's fictional example; it is **not** a real-news deliverable.

## How the loop works

1. The Hindu RSS section feeds provide story URLs and publication dates. The collector saves usable full-text articles.
2. Groq suggests 3–9 letter answers that appear in the saved story and writes news-specific clues. Code rejects invalid suggestions.
3. Backtracking places exactly eight connected answers in a 9×9 grid, forbidding stray word runs. Code derives clue numbers from the completed grid.
4. A fixed reader scans full articles for each persona's topic and extracts relevant sentences. The Groq player receives those notes, an unfilled grid, clue lengths, and all headlines; other topics supply headlines only. Code grades ordered guesses and enforces the 3/4/6 consecutive-miss limits.
5. If a persona falls outside 5–6 solved words, a fixed update rule adjusts clue detail for that persona's topic and the target number of answers absent from headlines. The three final dates never update the creator.

The full-grid JSON is never sent to the player model. Its request contains no answer field. The player makes one pass of ordered guesses; it does not revise answers based on crossing letters, a deliberate simplification noted in `one_page.md`.

## News-source and API references

- [The Hindu section RSS feed pattern](https://www.thehindu.com/sport/feeder/default.rss)
- [Groq OpenAI-compatible API](https://console.groq.com/docs/openai)
- [Groq model list](https://console.groq.com/docs/models)
