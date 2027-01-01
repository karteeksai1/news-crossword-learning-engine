"""Usage: python check_puzzle.py puzzle.json [more.json ...]

Compatibility checker reconstructed from the assignment's pasted checker.
Use the original supplied check_puzzle.py before submitting if you receive it.
"""

import json
import sys

from crossword_engine.validate import check


def main(files):
    if not files:
        print(__doc__.splitlines()[0])
        return 2
    bad = False
    for filename in files:
        try:
            with open(filename, encoding="utf-8") as stream:
                errors = check(json.load(stream))
        except (OSError, json.JSONDecodeError) as exc:
            errors = [f"bad file: {type(exc).__name__}: {exc}"]
        bad |= bool(errors)
        print(f"{'FAIL' if errors else 'PASS'} {filename}")
        for message in errors:
            print("  -", message)
    return int(bad)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
