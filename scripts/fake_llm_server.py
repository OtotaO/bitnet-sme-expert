#!/usr/bin/env python
"""A tiny OpenAI-compatible stand-in LLM, for running the whole stack with no keys.

It is not a model: it reads which output fields the DSPy prompt asks for and
fills them with canned values. That is enough to exercise everything *around*
the model for real — HTTP, routing, the DSPy adapters, streaming, token usage,
the OpenAI-compatible surface and MCP — against a live server process rather
than in-process mocks. (A model named ``...always-fails`` returns 503, for
exercising a fallback chain by hand.)

    make demo-offline        # starts this on :8089 and the API on :8000

or by hand::

    uv run python scripts/fake_llm_server.py --port 8089 &
    for r in ROUTER MATH CODE GENERAL; do
      export DSPY_LM_$r=openai/fake DSPY_LM_${r}_API_BASE=http://127.0.0.1:8089/v1
    done
    OPENAI_API_KEY=unused uv run uvicorn app.main:app

The answers are placeholders — never use this to produce an eval number.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections.abc import Iterator
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

app = FastAPI(title="fake-llm")

_FIELD = re.compile(r"\[\[ ## (\w+) ## \]\]")

_CANNED: dict[str, str] = {
    "reasoning": "Canned reasoning from the offline stand-in model.",
    "domain": "general",
    "confidence": "0.5",
    "answer": "This is a placeholder answer from the offline stand-in model.",
    "explanation": "A placeholder solution from the offline stand-in model.",
    "code": "def solution():\n    return 42",
    "next_thought": "Nothing to look up; finish.",
    "next_tool_name": "finish",
    "next_tool_args": "{}",
    "correct": "False",
}


def _completion_text(messages: list[dict[str, Any]]) -> str:
    """Fill the output fields the last user message asks for, in order."""
    last = next((m for m in reversed(messages) if m.get("role") == "user"), {})
    content = last.get("content", "")
    if isinstance(content, list):
        content = "".join(str(p.get("text", "")) for p in content)
    # DSPy ends the prompt with "Respond with the corresponding output fields,
    # starting with the field `[[ ## a ## ]]`, then `[[ ## b ## ]]`, ...".
    tail = content.rsplit("Respond with the corresponding output fields", 1)[-1]
    fields = [f for f in _FIELD.findall(tail) if f != "completed"]
    if not fields:
        return _CANNED["answer"]
    body = "\n\n".join(f"[[ ## {f} ## ]]\n{_CANNED.get(f, 'placeholder')}" for f in fields)
    return f"{body}\n\n[[ ## completed ## ]]"


def _usage(messages: list[dict[str, Any]], text: str) -> dict[str, int]:
    prompt = sum(len(str(m.get("content", ""))) for m in messages) // 4
    completion = max(1, len(text) // 4)
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }


@app.get("/v1/models")
async def models() -> dict[str, Any]:
    return {"object": "list", "data": [{"id": "fake", "object": "model", "owned_by": "local"}]}


@app.post("/v1/chat/completions", response_model=None)
async def chat(request: Request) -> Any:
    body = await request.json()
    messages = body.get("messages", [])
    model = body.get("model", "fake")
    if model.endswith("always-fails"):  # lets a demo exercise the fallback chain
        return JSONResponse(status_code=503, content={"error": {"message": "simulated outage"}})
    text = _completion_text(messages)
    base = {"id": f"chatcmpl-fake-{time.time_ns()}", "created": int(time.time()), "model": model}
    usage = _usage(messages, text)

    if not body.get("stream"):
        return {
            **base,
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": usage,
        }

    def frames() -> Iterator[str]:
        def frame(delta: dict[str, Any], finish: str | None = None, **extra: Any) -> str:
            chunk = {
                **base,
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                **extra,
            }
            return f"data: {json.dumps(chunk)}\n\n"

        yield frame({"role": "assistant", "content": ""})
        for i in range(0, len(text), 6):
            yield frame({"content": text[i : i + 6]})
            time.sleep(0.01)  # make the streaming visible
        yield frame({}, "stop")
        yield f"data: {json.dumps({**base, 'object': 'chat.completion.chunk', 'choices': [], 'usage': usage})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(frames(), media_type="text/event-stream")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8089)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
