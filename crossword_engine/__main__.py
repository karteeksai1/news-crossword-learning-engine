"""Command-line entry point: python -m crossword_engine --help."""

import argparse
import json
from pathlib import Path

from .news import collect
from .pipeline import default_dates, run_all
from .validate import check


def main():
    parser = argparse.ArgumentParser(description="Local news crossword learning engine")
    sub = parser.add_subparsers(dest="command", required=True)
    collect_parser = sub.add_parser("collect", help="Save The Hindu news snapshots for dates")
    collect_parser.add_argument("dates", nargs="+", help="YYYY-MM-DD dates")
    run_parser = sub.add_parser("run-all", help="One command: five training and three unseen dates")
    run_parser.add_argument("--dates", nargs=8, metavar="DATE", help="Eight chronological YYYY-MM-DD dates")
    run_parser.add_argument("--no-fetch", action="store_true", help="Use existing cached snapshots")
    run_parser.add_argument("--model", help="Groq model ID (default from GROQ_MODEL or openai/gpt-oss-20b)")
    run_parser.add_argument("--resume", type=Path, help="Continue a saved run after an API interruption")
    validate_parser = sub.add_parser("validate", help="Check exported JSON files")
    validate_parser.add_argument("files", nargs="+")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    if args.command == "collect":
        print(collect(args.dates, root / "data" / "news"))
    elif args.command == "run-all":
        folder = run_all(root, args.dates or default_dates(), model=args.model,
                         fetch=not args.no_fetch, resume_dir=args.resume)
        print(f"Completed run: {folder}")
    else:
        failed = False
        for filename in args.files:
            errors = check(json.loads(Path(filename).read_text(encoding="utf-8")))
            print(f"{'FAIL' if errors else 'PASS'} {filename}")
            for error in errors:
                print("  -", error)
            failed |= bool(errors)
        raise SystemExit(int(failed))


if __name__ == "__main__":
    main()
