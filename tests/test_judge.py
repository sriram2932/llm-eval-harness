"""Tests for the keyword judge."""

from eval_harness.judge import keyword_score

Q = {"id": "t1", "question": "What is retention?", "expected": "Money held back.",
     "keywords": ["retention", "held back", "defects"]}


def test_all_keywords_scores_1():
    score, reason, judge = keyword_score(Q, "Retention money is held back to cover defects.")
    assert score == 1.0
    assert judge == "keyword"
    assert "all 3 keywords" in reason


def test_some_keywords_scores_half():
    score, reason, _ = keyword_score(Q, "Retention money is held back.")
    assert score == 0.5
    assert "Missing" in reason
    assert "defects" in reason


def test_no_keywords_scores_0():
    score, reason, _ = keyword_score(Q, "The contractor finished on time.")
    assert score == 0.0
    assert "Found 0 of 3" in reason


def test_matching_is_case_insensitive():
    score, _, _ = keyword_score(Q, "RETENTION is HELD BACK for DEFECTS.")
    assert score == 1.0


def test_no_keywords_set_scores_0():
    score, _, _ = keyword_score({"id": "x", "keywords": []}, "Anything.")
    assert score == 0.0
