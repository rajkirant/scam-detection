#!/usr/bin/env python3
"""Checks bedrock_llm without calling AWS."""
import io
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["SCAM_LLM_MODEL"] = "bedrock/qwen.qwen3-32b-v1:0"
import bedrock_llm                                            # noqa: E402
import mcq_ontology as M                                      # noqa: E402

seen = {}


class Fake:
    def invoke_model(self, modelId, body):
        seen.update(id=modelId, body=json.loads(body))
        return {"body": io.BytesIO(json.dumps({
            "choices": [{"message": {"content": "B"}, "logprobs": {"content": [
                {"token": "B", "logprob": -0.1, "top_logprobs": [
                    {"token": "B", "logprob": -0.1},
                    {"token": "A", "logprob": -2.4}]}]}}],
            "usage": {"prompt_tokens": 35}}).encode())}


bedrock_llm._client = Fake()
text, steps = M.generate("Which?", 8, stop=["X"])
probs, how = M.read_letter(text, steps, 2)
assert seen["id"] == "qwen.qwen3-32b-v1:0"
assert seen["body"]["max_tokens"] == 8 and seen["body"]["stop"] == ["X"]
assert seen["body"]["messages"][0]["content"].endswith("/no_think")
assert text == "B" and how == "logprobs" and 0.9 < probs[1] < 0.92
assert bedrock_llm.from_reply({"choices": [{"message": {
    "content": "<think>\n\n</think>\n\nA"}}]})["response"] == "A"
# a tie goes to the letter that was written
LP = {"token": "A", "logprob": -0.7, "top_logprobs": [
    {"token": "B", "logprob": -0.69999}, {"token": "A", "logprob": -0.7}]}
M.generate = lambda *a, **k: ("A", [(LP["token"], [
    (x["token"], x["logprob"]) for x in LP["top_logprobs"]])])
Q = {"id": "q", "prompt": "?", "options": [
    {"id": "yes", "text": "Yes", "value": 0.0, "absence": True},
    {"id": "no", "text": "No", "value": 0.0, "absence": True}]}
assert M.ask("call", Q, {})["choice"] == 0
print("bedrock_llm: all good")
