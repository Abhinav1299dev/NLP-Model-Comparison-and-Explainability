"""Compare two reviewers' sheets and list what they disagree on.

    python -m training.agreement reviewer_a.csv reviewer_b.csv --out data/annotation/to_settle.csv

Prints Cohen's kappa, overall and per label, for the candidates both reviewers
labelled.  The output sheet has only the disagreements, with both labels and an
empty ``gold_relation`` to fill in together.  Merge it with
``build_dataset --reviewed`` once it is settled.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from models.model2 import LABELS
from training.data import REVIEW_COLUMNS, cohens_kappa, read_review_sheet


def compare(a: list[dict], b: list[dict]) -> tuple[dict, list[dict]]:
    """Return ``(summary, disagreements)`` for two lists of review rows."""
    first = {r["candidate_id"]: r for r in a if r["gold_relation"]}
    second = {r["candidate_id"]: r["gold_relation"] for r in b if r["gold_relation"]}
    shared = [i for i in first if i in second]
    if not shared:
        raise ValueError("The two sheets have no labelled candidate in common")
    x, y = [first[i]["gold_relation"] for i in shared], [second[i] for i in shared]
    summary = {
        "compared": len(shared),
        "only_in_one_sheet": len(first) + len(second) - 2 * len(shared),
        "agreement": round(sum(p == q for p, q in zip(x, y)) / len(shared), 4),
        "kappa": round(cohens_kappa(x, y), 4),
        # One label against the rest shows which definition the reviewers read differently.
        "kappa_per_label": {label: round(cohens_kappa([str(p == label) for p in x], [str(q == label) for q in y]), 4)
                            for label in LABELS if label in x or label in y},
    }
    disagreements = [{**first[i], "label_a": first[i]["gold_relation"], "label_b": second[i], "gold_relation": ""}
                     for i in shared if first[i]["gold_relation"] != second[i]]
    return summary, disagreements


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sheets", nargs=2, type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/annotation/to_settle.csv"))
    args = ap.parse_args()
    summary, disagreements = compare(*(read_review_sheet(s) for s in args.sheets))
    print(json.dumps(summary, indent=2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["label_a", "label_b", *REVIEW_COLUMNS], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(disagreements)
    print(f"{len(disagreements)} to settle, written to {args.out}")


if __name__ == "__main__":
    main()
