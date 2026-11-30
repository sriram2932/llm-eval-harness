# LLM Eval Harness

I kept changing a prompt, then guessing whether it got better or worse. That is a bad way to work. So I built a small harness that treats an LLM like code: a fixed set of test questions, a score for every answer, and a rerun after each prompt change.

You write a prompt, run the tests, change the prompt, run them again, and compare the two runs. No guessing.

## What it does

- Runs 40 test questions through a pluggable LLM client.
- Scores each answer with an LLM-as-judge step. By default that judge is a simple keyword rubric, so the score is easy to check by hand.
- Saves every run as JSON in `results/`, with the run id, timestamp, prompt version, model, per-question scores, overall pass rate, pass rate per category, and average score.
- Compares two runs and shows what changed, overall, per category, and per question.

The test set is in `data/questions.json`: 10 construction and QS questions (retention, progress claims, variation orders, concrete curing, BOQ measurement), 10 general knowledge, 10 arithmetic, and 10 short reasoning questions. Each question has an id, a category, a short factual expected answer, and keywords that must appear in a good answer. I wrote them myself, and I kept the expected answers short so they are easy to check.

## The stub, honestly

Out of the box, this repo does not call a real LLM. The default client is a deterministic local stub in `eval_harness/llm_client.py`. It answers from a small built-in knowledge map, so a demo run needs no key and no network.

That means stub scores are a demo of the harness, not a measure of a real model. A high stub score says the harness works. It says nothing about how GPT, Claude, or any other model would do on these questions.

The stub is also deliberately imperfect under the v1 prompt. It gives a partial answer on three questions and a wrong answer on two, so a run shows real failures instead of a perfect score. Under v2, it gives fuller answers on those five, so the compare step has something to show. That v2 improvement is built into the stub. A real model may react to the same prompt change differently, or not at all. Do not read the v1 to v2 change as proof that the v2 prompt is better for a real model. It only proves the compare step works.

## How to run it

You need Python 3.10 or newer. There are no runtime dependencies, only the standard library.

```bash
pip install -r requirements-dev.txt
python -m eval_harness list
python -m eval_harness run --prompt prompts/v1.txt --out results/run-v1.json
python -m eval_harness run --prompt prompts/v2.txt --out results/run-v2.json
python -m eval_harness compare results/run-v1.json results/run-v2.json
```

`list` shows the 40 questions grouped by category. `run` prints the pass rate and the per-category scores, and saves the full result as JSON.

## Prompts

Two prompt files ship in `prompts/`:

- `prompts/v1.txt`: a plain instruction, answer in one or two short sentences.
- `prompts/v2.txt`: the same task, plus "answer briefly and use plain words" and "do not add extra facts".

To try your own prompt, add a file to `prompts/` and pass it with `--prompt`. The prompt version in the result file is the file name without its suffix, so `prompts/v3.txt` becomes version `v3`.

## How scoring works

The default judge is a keyword rubric in `eval_harness/judge.py`:

- 1.0 if every expected keyword appears in the answer.
- 0.5 if some appear.
- 0.0 if none appear.

The reason for each score names the keywords found and the ones missed, so you can check it without trusting the code. A question passes if it scores 0.5 or more. The run file records the score, the reason, and which judge was used, for every question.

## Results from the stub

These are the real numbers from the runs saved in `results/`. They are stub runs, so read them as a demo of the harness, not as model results.

| Run | Prompt | Pass rate | Average score |
| --- | --- | --- | --- |
| run-v1 | v1 | 95.0% (38 of 40) | 0.9125 |
| run-v2 | v2 | 100.0% (40 of 40) | 0.9875 |

Per category, v1 scored 100% in arithmetic (avg 0.950) and general knowledge (avg 0.950), and 90% in construction and QS (avg 0.850) and reasoning (avg 0.900). In v2, every category reached 100% pass, with averages of 1.000 in arithmetic, general knowledge and reasoning, and 0.950 in construction and QS, because c09 still scores 0.5 there.

The compare step shows 5 questions changed between v1 and v2: a09, c05, c09, g08 and r04. The pass rate went up 5.0 points and the average score went up 0.075. Again, that change comes from the stub, not from a real model.

## Using a real model

Set these three env vars and pass `--client openai`:

```bash
export LLM_BASE_URL="https://api.openai.com/v1"
export LLM_API_KEY="your key here"
export LLM_MODEL="gpt-4o-mini"
python -m eval_harness run --prompt prompts/v1.txt --out results/run-real-v1.json --client openai
```

Any endpoint that follows the OpenAI chat completions shape should work. Never commit a key, and never put one in a file in this repo. The client reads it from the env only.

If you also set `LLM_JUDGE=1`, the judge asks the model to score each answer instead of using the keyword rubric. If the model reply cannot be read as JSON, the judge falls back to the keyword rubric and says so in the reason. The run file still records which judge was used for each question.

## Run the tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -v
```

22 tests, covering the judge scoring cases, runner pass rate maths, compare output, prompt loading, and full runs over the whole test set with both prompts. One test checks that every keyword in the test set appears in its own expected answer, so a question cannot fail on a keyword its expected answer never had.

## Scope, honestly

This is a small portfolio harness, not a production eval platform. The test set is 40 questions I wrote, the default judge is keyword matching, and the default client is a stub. Keyword matching cannot tell a good paraphrase from a bad one, and it can be fooled by an answer that repeats the keywords without understanding them. The value here is the workflow: fixed tests, scored runs, saved results, and a clean compare after each prompt change. Swap in a real model and a stronger judge, and the same workflow holds.
