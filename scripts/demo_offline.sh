#!/usr/bin/env bash
# Run the full service with no provider keys, against the stand-in LLM in
# scripts/fake_llm_server.py. Answers are placeholders; everything around the
# model (routing, streaming, usage, the OpenAI-compatible API) is real.
set -euo pipefail

FAKE_PORT="${FAKE_PORT:-8089}"
API_PORT="${API_PORT:-8000}"

uv run python scripts/fake_llm_server.py --port "$FAKE_PORT" &
FAKE_PID=$!
trap 'kill "$FAKE_PID" 2>/dev/null || true' EXIT

for role in ROUTER MATH CODE GENERAL; do
  export "DSPY_LM_${role}=openai/fake"
  export "DSPY_LM_${role}_API_BASE=http://127.0.0.1:${FAKE_PORT}/v1"
done
export OPENAI_API_KEY="${OPENAI_API_KEY:-unused-offline}"

echo "API on http://127.0.0.1:${API_PORT}  (docs: /docs, OpenAI base_url: /v1)"
uv run uvicorn app.main:app --host 127.0.0.1 --port "$API_PORT"
