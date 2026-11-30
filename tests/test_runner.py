"""Tests for the runner, prompt loading and pass rate maths."""

import json

import pytest

from eval_harness.llm_client import StubClient, make_client
from eval_harness.runner import (
    load_prompt,
    load_questions,
    prompt_version,
    run,
    summarise,
)


def test_load_questions_has_40():
    questions = load_questions()
    assert len(questions) == 40
    ids = [q["id"] for q in questions]
    assert len(set(ids)) == 40
    for q in questions:
        assert q["id"] and q["category"] and q["question"]
        assert q["expected"] and len(q["keywords"]) >= 1


def test_every_keyword_appears_in_expected_answer():
    questions = load_questions()
    for q in questions:
        for kw in q["keywords"]:
            assert kw.lower() in q["expected"].lower(), "%s keyword %r missing from expected answer" % (q["id"], kw)


def test_load_questions_has_four_categories():
    questions = load_questions()
    cats = sorted({q["category"] for q in questions})
    assert cats == ["arithmetic", "construction_qs", "general_knowledge", "reasoning"]
    for cat in cats:
        assert sum(1 for q in questions if q["category"] == cat) == 10


def test_prompt_loading_and_version(tmp_path):
    prompt_file = tmp_path / "v3.txt"
    prompt_file.write_text("  Answer briefly.  ", encoding="utf-8")
    assert load_prompt(prompt_file) == "Answer briefly."
    assert prompt_version(prompt_file) == "v3"
    assert prompt_version("prompts/v1.txt") == "v1"


def test_prompt_loading_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_prompt("prompts/does-not-exist.txt")


def test_summarise_pass_rate_math():
    rows = [
        {"category": "arithmetic", "score": 1.0, "passed": True},
        {"category": "arithmetic", "score": 0.5, "passed": True},
        {"category": "reasoning", "score": 0.0, "passed": False},
        {"category": "reasoning", "score": 1.0, "passed": True},
    ]
    summary = summarise(rows)
    assert summary["total"] == 4
    assert summary["passed"] == 3
    assert summary["pass_rate"] == 0.75
    assert summary["average_score"] == 0.625
    assert summary["per_category"]["arithmetic"]["pass_rate"] == 1.0
    assert summary["per_category"]["reasoning"]["pass_rate"] == 0.5
    assert summary["per_category"]["reasoning"]["average_score"] == 0.5


def test_full_run_v1_real_numbers():
    questions = load_questions()
    result = run(questions, load_prompt("prompts/v1.txt"), "prompts/v1.txt", client=StubClient())
    assert result["total"] == 40
    assert result["passed"] == 38
    assert result["pass_rate"] == 0.95
    assert result["average_score"] == 0.9125
    assert result["model"] == "stub-local"
    assert result["judge"] == "keyword"
    assert result["prompt_version"] == "v1"
    assert set(result["per_category"]) == {"arithmetic", "construction_qs", "general_knowledge", "reasoning"}


def test_full_run_v2_beats_v1():
    questions = load_questions()
    v1 = run(questions, load_prompt("prompts/v1.txt"), "prompts/v1.txt", client=StubClient())
    v2 = run(questions, load_prompt("prompts/v2.txt"), "prompts/v2.txt", client=StubClient())
    assert v2["passed"] == 40
    assert v2["pass_rate"] == 1.0
    assert v2["average_score"] == 0.9875
    assert v2["pass_rate"] > v1["pass_rate"]


def test_run_with_limit_and_small_subset():
    questions = load_questions()
    result = run(questions, "Answer.", "prompts/v1.txt", client=StubClient(), limit=5)
    assert result["total"] == 5
    assert len(result["results"]) == 5
    assert all("score" in r and "reason" in r and "judge" in r for r in result["results"])


def test_make_client_unknown_raises():
    with pytest.raises(ValueError):
        make_client("nope")


def test_stub_unknown_question():
    client = StubClient()
    assert client.generate({"id": "zzz", "question": "?"}, "") == "I do not know."
