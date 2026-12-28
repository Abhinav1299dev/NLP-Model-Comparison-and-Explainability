"""The report must show exactly what the model returned, and must not run markup from its input."""

from report import render

PAIR = {
    "head": "Guduchi", "tail": "Jwara", "relation": "TREATS", "head_type": "HERB", "tail_type": "DISEASE",
    "head_span": (0, 7), "tail_span": (14, 19), "allowed_labels": ["NO_RELATION", "TREATS"],
    "probabilities": {"NO_RELATION": 0.14, "TREATS": 0.24, "REDUCES": 0.46},
    "token_attributions": [
        {"token": "Guduchi", "start": 0, "end": 7, "score": 0.2},
        {"token": "cures", "start": 8, "end": 13, "score": 0.1},
        {"token": "Jwara", "start": 14, "end": 19, "score": 0.15},
        {"token": ".", "start": 19, "end": 20, "score": 0.5},
    ],
}


def test_shows_the_relation_with_its_real_probability():
    page = render([("Guduchi cures Jwara.", [PAIR])])
    assert "Guduchi treats Jwara" in page
    assert "<dd>24%</dd>" in page
    assert "Reduces" not in page  # not a possible label for a herb and a disease


def test_marks_the_pair_and_ignores_punctuation_when_shading():
    page = render([("Guduchi cures Jwara.", [PAIR])])
    assert 'class="head"' in page and 'class="tail"' in page
    assert "/0.38)" in page  # the strongest word, not the full stop, sets the scale


def test_says_when_nothing_was_found():
    assert "No relation found." in render([("Nothing here.", [])])


def test_escapes_the_input():
    page = render([("<script>alert(1)</script>", [])])
    assert "<script>" not in page
