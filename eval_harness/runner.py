"""Run the test set through a client and score every answer."""

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .judge import score_answer
from .llm_client import make_client

PASS_THRESHOLD = 0.5


def load_questions(path=None):
    """Load data/questions.json. Raises FileNotFoundError if it is missing."""
    if path is None:
        path = Path(__file__).resolve().parent.parent / "data" / "questions.json"
    with open(path, encoding="utf-8") as fh:
        questions = json.load(fh)
    return questions


def load_prompt(path):
    """Load a prompt file. Raises FileNotFoundError if it is missing."""
    with open(path, encoding="utf-8") as fh:
        return fh.read().strip()


def prompt_version(path):
    """Prompt version is the file name without its suffix, for example v1."""
    return Path(path).stem


def summarise(results):
    """Pass rate and average score, overall and per category."""
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    average = round(sum(r["score"] for r in results) / total, 4) if total else 0.0
    per_category = {}
    for r in results:
        cat = per_category.setdefault(r["category"], {"total": 0, "passed": 0, "scores": []})
        cat["total"] += 1
        cat["passed"] += 1 if r["passed"] else 0
        cat["scores"].append(r["score"])
    for cat, values in per_category.items():
        values["pass_rate"] = round(values["passed"] / values["total"], 4) if values["total"] else 0.0
        values["average_score"] = round(sum(values["scores"]) / len(values["scores"]), 4)
        del values["scores"]
    return {
        "total": total,
        "passed": passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "average_score": average,
        "per_category": per_category,
    }


def run(questions, prompt_text, prompt_file, client=None, limit=None):
    """Run questions through the client and judge every answer."""
    client = client or make_client("stub")
    if limit is not None:
        questions = questions[:limit]
    rows = []
    for q in questions:
        answer = client.generate(q, prompt_text)
        score, reason, judge_name = score_answer(q, answer, client)
        rows.append({
            "id": q["id"],
            "category": q["category"],
            "question": q["question"],
            "expected": q.get("expected", ""),
            "keywords": q.get("keywords", []),
            "answer": answer,
            "score": score,
            "passed": score >= PASS_THRESHOLD,
            "reason": reason,
            "judge": judge_name,
        })
    summary = summarise(rows)
    return {
        "run_id": uuid.uuid4().hex[:12],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "prompt_version": prompt_version(prompt_file) if prompt_file else "unknown",
        "prompt_file": str(prompt_file) if prompt_file else "",
        "model": client.name,
        "judge": rows[0]["judge"] if rows else "keyword",
        "pass_threshold": PASS_THRESHOLD,
        **summary,
        "results": rows,
    }


def save_result(result, out_path):
    """Save a run result as JSON, creating the folder if needed."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    return out


def load_result(path):
    """Load a saved run result file."""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def compare_results(first, second):
    """Compare two saved runs. Returns a dict and a printable report."""
    by_id_first = {r["id"]: r for r in first["results"]}
    by_id_second = {r["id"]: r for r in second["results"]}
    changed = []
    for qid in sorted(set(by_id_first) | set(by_id_second)):
        a = by_id_first.get(qid)
        b = by_id_second.get(qid)
        old = a["score"] if a else None
        new = b["score"] if b else None
        if old != new:
            changed.append({
                "id": qid,
                "category": (b or a)["category"],
                "question": (b or a)["question"],
                "old_score": old,
                "new_score": new,
            })
    per_category = {}
    for cat in sorted(set(first["per_category"]) | set(second["per_category"])):
        a = first["per_category"].get(cat, {"pass_rate": 0.0})
        b = second["per_category"].get(cat, {"pass_rate": 0.0})
        per_category[cat] = round(b["pass_rate"] - a["pass_rate"], 4)
    report = compare_report(first, second, changed, per_category)
    return {
        "first": first.get("prompt_version"),
        "second": second.get("prompt_version"),
        "overall_pass_rate_change": round(second["pass_rate"] - first["pass_rate"], 4),
        "average_score_change": round(second["average_score"] - first["average_score"], 4),
        "per_category_pass_rate_change": per_category,
        "changed": changed,
        "report": report,
    }


def compare_report(first, second, changed, per_category):
    """Plain text report for compare_results()."""
    lines = []
    lines.append("Compare: %s -> %s" % (first.get("prompt_version"), second.get("prompt_version")))
    lines.append("Overall pass rate: %.1f%% -> %.1f%% (change %+.1f points)" % (
        first["pass_rate"] * 100, second["pass_rate"] * 100,
        (second["pass_rate"] - first["pass_rate"]) * 100))
    lines.append("Average score: %.3f -> %.3f (change %+.3f)" % (
        first["average_score"], second["average_score"],
        second["average_score"] - first["average_score"]))
    lines.append("Per category pass rate change:")
    for cat, change in sorted(per_category.items()):
        lines.append("  %s: %+.1f points" % (cat, change * 100))
    lines.append("Changed questions (%d):" % len(changed))
    if not changed:
        lines.append("  None. Every question scored the same.")
    for c in changed:
        lines.append("  %s (%s): %s -> %s  %s" % (
            c["id"], c["category"], c["old_score"], c["new_score"], c["question"]))
    return "\n".join(lines)
