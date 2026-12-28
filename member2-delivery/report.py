"""Write the model's predictions for one or more sentences to a readable HTML page.

    python report.py "Guduchi cures Jwara and pacifies Pitta." --out report.html

Everything on the page comes from ``predict_detailed``: the relation, its probability and the
attention-rollout weight of each word. Needs trained weights, like ``predict``.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from html import escape
from pathlib import Path

STYLE = """
body{margin:0;background:#fff;color:#1c2430;font:16px/1.55 "Segoe UI",system-ui,sans-serif}
main{max-width:920px;margin:0 auto;padding:36px 32px}
h1{font-size:24px;margin:0 0 4px}p{margin:0}.note{color:#5b6673}
section{margin-top:30px;border-top:1px solid #d9dee4;padding-top:22px}
h2{font-size:21px;font-weight:600;margin:0 0 18px}
.pair{display:grid;grid-template-columns:minmax(0,1fr) 250px;gap:32px;padding:16px 0}
.pair+.pair{border-top:1px solid #edf0f3}
.relation{font-weight:600;margin-bottom:12px}.relation small{font-weight:400;color:#5b6673;font-size:14px}
.words span{display:inline-block;padding:3px 6px;margin:0 3px 5px 0;border-radius:3px}
.words .head,.words .tail{box-shadow:inset 0 -2px #1c2430}
dl{display:grid;grid-template-columns:118px 1fr 40px;gap:5px 8px;margin:0;font-size:14px;align-items:center}
dt{color:#5b6673}dt.on{color:#1c2430;font-weight:600}dd{margin:0;text-align:right;font-variant-numeric:tabular-nums}
.bar{height:8px;background:#edf0f3}.bar i{display:block;height:100%;background:#a9b4bf}.on+.bar i{background:#0f6b6b}
@media(max-width:700px){.pair{grid-template-columns:minmax(0,1fr)}}
"""


def _readable(label: str) -> str:
    return label.replace("_", " ").capitalize()


def _words(pair: dict) -> str:
    """The sentence, each word shaded by its share of the largest attention weight."""
    words = [w for w in pair["token_attributions"] if any(c.isalnum() for c in w["token"])]
    top = max((w["score"] for w in words), default=0) or 1
    spans = []
    for w in words:
        role = next((name for name in ("head", "tail")
                     if pair[f"{name}_span"][0] <= w["start"] < pair[f"{name}_span"][1]), "")
        spans.append(f'<span class="{role}" style="background:rgb(15 107 107/{0.38 * w["score"] / top:.2f})" '
                     f'title="{w["score"]:.3f}">{escape(w["token"])}</span>')
    return "".join(spans)


def _pair(pair: dict) -> str:
    rows = "".join(
        f'<dt class="{"on" if label == pair["relation"] else ""}">{escape(_readable(label))}</dt>'
        f'<div class="bar"><i style="width:{p:.0%}"></i></div><dd>{p:.0%}</dd>'
        for label, p in pair["probabilities"].items() if label in pair["allowed_labels"])
    return (
        f'<div class="pair"><div><p class="relation">{escape(pair["head"])} '
        f'{escape(_readable(pair["relation"]).lower())} {escape(pair["tail"])} '
        f'<small>{escape(pair["head_type"].lower())} and {escape(pair["tail_type"].lower())}</small></p>'
        f'<div class="words">{_words(pair)}</div></div><dl>{rows}</dl></div>')


def render(results: Iterable[tuple[str, list[dict]]]) -> str:
    """Return the page for ``(sentence, predict_detailed(sentence))`` pairs."""
    sections = "".join(
        f"<section><h2>{escape(text)}</h2>"
        + ("".join(map(_pair, pairs)) or '<p class="note">No relation found.</p>') + "</section>"
        for text, pairs in results)
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>Relations found</title><style>{STYLE}</style><main><h1>Relations found</h1>"
        '<p class="note">Darker words had more weight in the attention rollout. Underlined words are the pair. '
        "Only labels that are possible for the two types are listed, so they may not add up to 100%.</p>"
        f"{sections}</main></html>")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sentences", nargs="+")
    parser.add_argument("--out", type=Path, default=Path("report.html"))
    args = parser.parse_args()

    from models.model2 import predict_detailed

    args.out.write_text(render([(s, predict_detailed(s)) for s in args.sentences]), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
