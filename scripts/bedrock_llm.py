"""Amazon Bedrock in place of Ollama, for a model named "bedrock/<model id>".
Takes an Ollama /api/generate payload and returns an Ollama-shaped reply, so
the callers do not change. Needs boto3 and an AWS login (CloudShell has both)."""
import json
import os
import re

PREFIX = "bedrock/"
_client = None


def _get_client():
    global _client
    if _client is None:
        import boto3
        from botocore.config import Config
        _client = boto3.client(
            "bedrock-runtime",
            region_name=os.environ.get("SCAM_BEDROCK_REGION", "us-east-1"),
            config=Config(retries={"max_attempts": 8, "mode": "adaptive"},
                          read_timeout=300, max_pool_connections=32))
    return _client


def to_body(payload):
    opts = payload.get("options") or {}
    prompt = payload["prompt"]
    if "qwen3-32b" in payload["model"]:
        prompt += "\n/no_think"      # this one thinks aloud unless told not to
    body = {"messages": [{"role": "user", "content": prompt}],
            "temperature": opts.get("temperature", 0.0),
            "max_tokens": opts.get("num_predict", 300)}
    for key in ("stop", "seed"):
        if opts.get(key) is not None:
            body[key] = opts[key]
    if payload.get("logprobs"):
        body["logprobs"] = True
        body["top_logprobs"] = payload.get("top_logprobs", 5)
    return body


def from_reply(out):
    choice = out["choices"][0]
    text = choice["message"].get("content") or ""
    return {"response": re.sub(r"^\s*<think>.*?</think>\s*", "", text,
                               flags=re.S),
            "logprobs": (choice.get("logprobs") or {}).get("content") or [],
            "prompt_eval_count": (out.get("usage") or {}).get("prompt_tokens")}


def generate(payload):
    try:
        r = _get_client().invoke_model(
            modelId=payload["model"][len(PREFIX):],
            body=json.dumps(to_body(payload)))
        return from_reply(json.loads(r["body"].read()))
    except Exception as e:
        raise RuntimeError("bedrock could not answer (%s): %s"
                           % (type(e).__name__, str(e)[:300]))
