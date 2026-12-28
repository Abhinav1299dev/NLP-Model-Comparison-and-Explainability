"""Print the relations in some text, one JSON object per line.

    python extract.py "Guduchi cures Jwara and pacifies Pitta."
    python extract.py --file notes.txt > relations.jsonl
    cat notes.txt | python extract.py

Needs trained weights, like ``predict``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from models.model2 import Model2NotAvailableError, predict


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("text", nargs="*", help="read from standard input when neither this nor --file is given")
    parser.add_argument("--file", type=Path, help="UTF-8 text file")
    parser.add_argument("--min-confidence", type=float, default=0.0, metavar="P")
    args = parser.parse_args(argv)
    if args.text and args.file:
        parser.error("give either text or --file, not both")

    text = args.file.read_text(encoding="utf-8") if args.file else "\n".join(args.text) or sys.stdin.read()
    try:
        relations = predict(text)
    except Model2NotAvailableError as exc:
        print(exc, file=sys.stderr)
        return 2
    for relation in relations:
        if relation["confidence"] >= args.min_confidence:
            print(json.dumps(relation, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
