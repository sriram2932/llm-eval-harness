"""LLM-as-judge scoring.

With the stub client, the judge is a deterministic keyword rubric:
1.0 if every expected keyword appears in the answer, 0.5 if some
appear, 0.0 if none appear. The reason names the keywords found and
the ones missed, so a score can be checked by hand.

With a real OpenAI-compatible endpoint configured, the judge may ask
the model to score instead. That path is in score_with_model(). It
falls back to the keyword rubric if the model reply cannot be read
as JSON. Either way, the run file records which judge was used.
"""

import json
import os


def _normalise(text):
    return " ".join((text or "").lower().split())


def keyword_score(question, answer):
    """Score an answer against its expected keywords.

    Returns (score, reason, judge_name).
    """
    keywords = question.get("keywords", [])
    text = _normalise(answer)
    found = [k for k in keywords if _normalise(k) in text]
    missing = [k for k in keywords if _normalise(k) not in text]
    if not keywords:
        return 0.0, "No keywords were set for this question.", "keyword"
    if len(found) == len(keywords):
        score = 1.0
    elif found:
        score = 0.5
    else:
        score = 0.0
    if missing:
        reason = "Found %d of %d keywords: %s. Missing: %s." % (
            len(found), len(keywords), ", ".join(found) or "none", ", ".join(missing))
    else:
        reason = "Found all %d keywords: %s." % (len(found), ", ".join(found))
    return score, reason, "keyword"


def score_with_model(question, answer, client):
    """Ask a real model to score an answer, with keyword fallback."""
    prompt = (
        "Score this answer from 0 to 1. Reply with JSON only, "
        "like {\"score\": 1.0, \"reason\": \"short reason\"}. "
        "Question: %s Expected answer: %s Answer: %s"
        % (question["question"], question.get("expected", ""), answer)
    )
    try:
        raw = client.generate(
            {"id": "judge", "question": prompt}, prompt_text="You are a strict judge."
        )
        payload = json.loads(raw[raw.find("{"):raw.rfind("}") + 1])
        score = float(payload["score"])
        score = max(0.0, min(1.0, score))
        return score, str(payload.get("reason", "")), "llm-judge"
    except Exception:
        score, reason, _ = keyword_score(question, answer)
        return score, reason + " (LLM judge reply could not be read, keyword score used.)", "keyword-fallback"


def score_answer(question, answer, client=None):
    """Score one answer. Uses the LLM judge only if a real client is set."""
    use_llm_judge = os.environ.get("LLM_JUDGE", "").lower() in ("1", "true", "yes")
    if use_llm_judge and client is not None and client.name != "stub-local":
        return score_with_model(question, answer, client)
    return keyword_score(question, answer)
