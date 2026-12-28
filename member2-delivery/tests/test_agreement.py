"""Tests for comparing two reviewers."""

import pytest

from training.agreement import compare


def _sheet(labels):
    return [{"candidate_id": str(i), "gold_relation": label, "head": f"h{i}"} for i, label in enumerate(labels)]


def test_reports_kappa_and_lists_the_disagreements():
    a = _sheet(["TREATS", "TREATS", "NO_RELATION", "NO_RELATION", "REDUCES"])
    b = _sheet(["TREATS", "NO_RELATION", "NO_RELATION", "NO_RELATION", None])
    summary, rows = compare(a, b)
    assert (summary["compared"], summary["only_in_one_sheet"]) == (4, 1)
    assert summary["agreement"] == 0.75 and summary["kappa"] == 0.5
    (row,) = rows
    assert (row["head"], row["label_a"], row["label_b"], row["gold_relation"]) == ("h1", "TREATS", "NO_RELATION", "")


def test_sheets_without_common_labels_are_an_error():
    with pytest.raises(ValueError, match="no labelled candidate in common"):
        compare(_sheet(["TREATS"]), _sheet([None]))
