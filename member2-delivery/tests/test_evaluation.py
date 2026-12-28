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


def test_interval_contains_the_score_and_is_repeatable():
    y_true = ["TREATS", "NO_RELATION", "TREATS", "NO_RELATION"] * 5
    y_pred = ["TREATS", "NO_RELATION", "NO_RELATION", "NO_RELATION"] * 5
    y_pred[-2] = "TREATS"
    groups = [f"G{i // 4}" for i in range(20)]
    low, high = evaluate.macro_f1_interval(y_true, y_pred, groups, samples=200)
    assert low <= evaluate._metrics(y_true, y_pred)["macro_f1"] <= high
    assert [low, high] == evaluate.macro_f1_interval(y_true, y_pred, groups, samples=200)


def test_no_interval_from_a_single_chapter():
    assert evaluate.macro_f1_interval(["TREATS"] * 3, ["TREATS"] * 3, ["G0"] * 3) is None


def test_calibration_error():
    assert evaluate.calibration_error([True, True, True, False], [0.75] * 4) == 0.0
    assert evaluate.calibration_error([False, False], [0.9, 0.9]) == 0.9   # sure and wrong
    assert evaluate.calibration_error([True, False], [1.0, 1.0]) == 0.5    # 1.0 falls in the last bin


def test_temperature_softens_an_overconfident_model():
    torch = pytest.importorskip("torch")
    scores = torch.tensor([[8.0, 0.0]] * 4)          # almost certain of the first label
    targets = torch.tensor([0, 0, 0, 1])             # but right three times in four
    t = evaluate.fit_temperature(scores, targets)
    assert t > 1
    assert float(torch.softmax(scores[0] / t, 0)[0]) == pytest.approx(0.75, abs=0.02)
