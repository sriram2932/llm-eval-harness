"""Command line interface.

Usage:
  python -m eval_harness run --prompt prompts/v1.txt --out results/run-v1.json
  python -m eval_harness compare results/run-v1.json results/run-v2.json
  python -m eval_harness list
"""

import argparse
import sys
from pathlib import Path

from .llm_client import make_client
from .runner import compare_results, load_prompt, load_questions, load_result, run, save_result


def cmd_run(args):
    questions = load_questions(args.questions)
    prompt_text = load_prompt(args.prompt)
    client = make_client(args.client)
    result = run(questions, prompt_text, args.prompt, client=client, limit=args.limit)
    out = save_result(result, args.out)
    print("Run %s" % result["run_id"])
    print("Prompt: %s  Model: %s  Judge: %s" % (
        result["prompt_version"], result["model"], result["judge"]))
    print("Pass rate: %.1f%% (%d of %d passed)" % (
        result["pass_rate"] * 100, result["passed"], result["total"]))
    print("Average score: %.3f" % result["average_score"])
    for cat, values in sorted(result["per_category"].items()):
        print("  %s: %.1f%% pass, avg %.3f" % (
            cat, values["pass_rate"] * 100, values["average_score"]))
    print("Saved to %s" % out)
    return 0


def cmd_compare(args):
    first = load_result(args.first)
    second = load_result(args.second)
    result = compare_results(first, second)
    print(result["report"])
    return 0


def cmd_list(args):
    questions = load_questions(args.questions)
    counts = {}
    for q in questions:
        counts[q["category"]] = counts.get(q["category"], 0) + 1
    print("Test set: %d questions" % len(questions))
    for cat, count in sorted(counts.items()):
        print("  %s: %d" % (cat, count))
    for q in questions:
        print("  %s [%s] %s" % (q["id"], q["category"], q["question"]))
    return 0


def build_parser():
    parser = argparse.ArgumentParser(prog="eval_harness", description="Test your AI like code.")
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run", help="Run the test set and save a result file.")
    p_run.add_argument("--prompt", required=True, help="Prompt file, for example prompts/v1.txt")
    p_run.add_argument("--out", required=True, help="Where to save the result JSON")
    p_run.add_argument("--questions", default=None, help="Path to questions.json")
    p_run.add_argument("--client", default="stub", choices=["stub", "openai"],
                       help="stub is the default local demo client")
    p_run.add_argument("--limit", type=int, default=None, help="Run only the first N questions")
    p_run.set_defaults(func=cmd_run)
    p_cmp = sub.add_parser("compare", help="Compare two saved result files.")
    p_cmp.add_argument("first")
    p_cmp.add_argument("second")
    p_cmp.set_defaults(func=cmd_compare)
    p_list = sub.add_parser("list", help="Show the test set summary.")
    p_list.add_argument("--questions", default=None)
    p_list.set_defaults(func=cmd_list)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
