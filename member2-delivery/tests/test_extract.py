"""Tests for the command line tool, with the model replaced by fixed answers."""

import io
import json

import extract
from models.model2 import Model2NotAvailableError

FOUND = [{"head": "Guduchi", "relation": "TREATS", "tail": "Jwara", "confidence": 0.8},
         {"head": "Guduchi", "relation": "REDUCES", "tail": "Pitta", "confidence": 0.3}]


def test_prints_one_json_object_per_line(monkeypatch, capsys):
    monkeypatch.setattr(extract, "predict", lambda text: FOUND)
    assert extract.main(["Guduchi cures Jwara."]) == 0
    assert [json.loads(line) for line in capsys.readouterr().out.splitlines()] == FOUND


def test_min_confidence(monkeypatch, capsys):
    monkeypatch.setattr(extract, "predict", lambda text: FOUND)
    extract.main(["x", "--min-confidence", "0.5"])
    assert len(capsys.readouterr().out.splitlines()) == 1


def test_reads_a_file_or_standard_input(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(extract, "predict", lambda text: seen.append(text) or [])
    (tmp_path / "in.txt").write_text("kuṣṭha", encoding="utf-8")
    extract.main(["--file", str(tmp_path / "in.txt")])
    monkeypatch.setattr("sys.stdin", io.StringIO("piped"))
    extract.main([])
    assert seen == ["kuṣṭha", "piped"]


def test_missing_weights_give_a_message_not_a_traceback(monkeypatch, capsys):
    def unavailable(text):
        raise Model2NotAvailableError("weights are missing")

    monkeypatch.setattr(extract, "predict", unavailable)
    assert extract.main(["x"]) == 2
    assert "weights are missing" in capsys.readouterr().err
