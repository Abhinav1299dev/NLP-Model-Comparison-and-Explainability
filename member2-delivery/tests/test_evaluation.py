"""Tests for the evaluation maths, on small hand-made label lists."""

from __future__ import annotations

import pytest

from training import evaluate


def _records(labels, groups=None):
    return [{"gold_relation": None, "weak_relation": l, "label_origin": "weak_positive", "group": g}
            for l, g in zip(labels, groups or ["G0"] * len(labels))]


def test_majority_baseline_shows_why_accuracy_is_not_enough():
    res = evaluate.majority_baseline(["NO_RELATION"] * 9 + ["TREATS"])
    assert res["accuracy"] == 0.9
    assert res["per_label"]["TREATS"]["f1"] == 0.0
    assert res["macro_f1"] < 0.5
