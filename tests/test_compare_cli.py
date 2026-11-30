"""Tests for compare and the CLI."""

import json

import pytest

from eval_harness.cli import main
from eval_harness.llm_client import StubClient
from eval_harness.runner import compare_results, load_prompt, load_questions, run


def _two_runs():
    questions = load_questions()
    v1 = run(questions, load_prompt("prompts/v1.txt"), "prompts/v1.txt", client=StubClient())
    v2 = run(questions, load_prompt("prompts/v2.txt"), "prompts/v2.txt", client=StubClient())
    return v1, v2


def test_compare_detects_change():
    v1, v2 = _two_runs()
    out = compare_results(v1, v2)
    assert out["overall_pass_rate_change"] == 0.05
    assert out["average_score_change"] == 0.075
    assert len(out["changed"]) == 5
    assert {c["id"] for c in out["changed"]} == {"c05", "c09", "g08", "a09", "r04"}
    assert "95.0% -> 100.0%" in out["report"]
    assert "c05" in out["report"]


def test_compare_same_run_has_no_changes():
    v1, _ = _two_runs()
    out = compare_results(v1, v1)
    assert out["overall_pass_rate_change"] == 0.0
    assert out["changed"] == []
    assert "None. Every question scored the same." in out["report"]


def test_compare_per_category_change():
    v1, v2 = _two_runs()
    out = compare_results(v1, v2)
    assert out["per_category_pass_rate_change"]["construction_qs"] == 0.1
    assert out["per_category_pass_rate_change"]["reasoning"] == 0.1


def test_cli_list_shows_40(capsys):
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "Test set: 40 questions" in out
    assert "construction_qs: 10" in out


def test_cli_run_subset_and_compare(capsys, tmp_path):
    out1 = tmp_path / "r1.json"
    out2 = tmp_path / "r2.json"
    assert main(["run", "--prompt", "prompts/v1.txt", "--out", str(out1), "--limit", "5"]) == 0
    assert main(["run", "--prompt", "prompts/v2.txt", "--out", str(out2), "--limit", "5"]) == 0
    assert json.loads(out1.read_text())["total"] == 5
    assert main(["compare", str(out1), str(out2)]) == 0
    out = capsys.readouterr().out
    assert "Compare: v1 -> v2" in out
    assert "Changed questions" in out


def test_cli_compare_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        main(["compare", str(tmp_path / "nope.json"), str(tmp_path / "nope2.json")])
