"""Pluggable LLM client.

The default client is a deterministic local stub. It answers from a
small built-in knowledge map, so a demo run needs no key, no network
and no real model. Stub scores are a demo of the harness, not a
measure of a real model.

The optional OpenAI-compatible client talks to any endpoint that
follows the OpenAI chat completions shape. Set LLM_BASE_URL,
LLM_API_KEY and LLM_MODEL. Never put a key in a file or in git.
"""

import json
import os
import urllib.request

# Answers the stub knows. Most match the expected answers in
# data/questions.json. Five are deliberately weaker under the plain
# v1 prompt, so a run shows what a prompt change can do. See the
# README for the honest limit this puts on stub scores.
STUB_ANSWERS = {
    "c01": "Retention money is money held back from payments to a contractor to cover defects during the defects liability period.",
    "c02": "A claim by a contractor for payment for work completed to date, usually submitted monthly.",
    "c03": "A written instruction to change the scope of work, which can change the contract sum and time.",
    "c04": "Bill of Quantities, a list of measured work items with quantities used to price a project.",
    "c05": "Curing keeps concrete moist so it gains strength.",
    "c06": "Temporary moulds that hold wet concrete in shape until it sets and gains strength.",
    "c07": "Steel reinforcement gives concrete tensile strength because concrete alone is weak in tension.",
    "c08": "Concrete is measured in cubic metres, written as m3.",
    "c09": "The contractor fixes problems after handover.",
    "c10": "A formal offer by a contractor to carry out work for a stated price, submitted in response to an invitation.",
    "g01": "Singapore is a city state, so Singapore itself is the capital.",
    "g02": "Water boils at 100 degrees Celsius at sea level.",
    "g03": "Jupiter is the largest planet in our solar system.",
    "g04": "Plants take in carbon dioxide for photosynthesis and release oxygen.",
    "g05": "William Shakespeare wrote Romeo and Juliet.",
    "g06": "There are seven continents on Earth.",
    "g07": "The currency of Japan is the yen.",
    "g08": "Light travels very fast, about 300,000 kilometres per second.",
    "g09": "The chemical symbol for gold is Au.",
    "g10": "Humans first landed on the Moon in 1969.",
    "a01": "45.",
    "a02": "63.",
    "a03": "12.",
    "a04": "30.",
    "a05": "163.",
    "a06": "40 square metres.",
    "a07": "256.",
    "a08": "20.",
    "a09": "9 percent of SGD 100 is SGD 9.",
    "a10": "30 blocks per hour.",
    "r01": "32, each number doubles.",
    "r02": "Carrot, because it is a vegetable and the others are fruit.",
    "r03": "Milo is an animal.",
    "r04": "Yes, it rained.",
    "r05": "15 years old.",
    "r06": "South.",
    "r07": "SGD 20.",
    "r08": "0.05, 0.15, 0.5, 0.55.",
    "r09": "11:30 am.",
    "r10": "They weigh the same, both are 1 kg.",
}

# When the prompt asks for a brief answer in plain words, the stub
# gives the fuller, plainer answer for the five weak questions above.
# This is a simulation inside the stub, not a real model reacting to
# a prompt. A real model may react differently, or not at all.
STUB_V2_IMPROVED = {
    "c05": "Curing keeps concrete moist so it gains strength and does not crack from drying too fast.",
    "c09": "The contractor must fix defects after practical completion.",
    "g08": "About 300,000 kilometres per second in a vacuum.",
    "a09": "SGD 9, so the total is SGD 109.",
    "r04": "No, the ground could be wet for another reason, such as watering.",
}


class StubClient:
    """Deterministic local stand-in for a real LLM."""

    name = "stub-local"

    def generate(self, question, prompt_text=""):
        prompt = (prompt_text or "").lower()
        qid = question["id"]
        if "briefly" in prompt and qid in STUB_V2_IMPROVED:
            return STUB_V2_IMPROVED[qid]
        return STUB_ANSWERS.get(qid, "I do not know.")


class OpenAICompatibleClient:
    """Thin client for an OpenAI-compatible chat endpoint."""

    def __init__(self, base_url=None, api_key=None, model=None):
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "")).rstrip("/")
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "")
        self.model = model or os.environ.get("LLM_MODEL", "gpt-4o-mini")
        if not self.base_url:
            raise ValueError("Set LLM_BASE_URL to use the OpenAI-compatible client.")
        if not self.api_key:
            raise ValueError("Set LLM_API_KEY to use the OpenAI-compatible client.")

    @property
    def name(self):
        return self.model

    def generate(self, question, prompt_text=""):
        url = self.base_url + "/chat/completions"
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": prompt_text or "Answer briefly."},
                {"role": "user", "content": question["question"]},
            ],
            "temperature": 0,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + self.api_key,
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return payload["choices"][0]["message"]["content"].strip()


def make_client(kind="stub"):
    """Return a client by name: stub (default) or openai."""
    if kind == "openai":
        return OpenAICompatibleClient()
    if kind == "stub":
        return StubClient()
    raise ValueError("Unknown client: %s (use stub or openai)" % kind)
