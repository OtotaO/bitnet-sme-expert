# AGENTS.md — orientation for AI/agent sessions

Read this first, then [`docs/strategy.md`](docs/strategy.md). It exists so a fresh
session can continue this project's work without re-deriving its context.

> Repo is `bitnet-sme-expert` (historical name); the package / CLI / import path
> are `dspy-sme-expert` / `dspy_sme`. Same project.

## What this is

A FastAPI service that routes questions to per-domain `dspy.Module` experts
(math = ReAct + sympy, code/general = ChainOfThought) over LiteLLM, regression-
gated in CI against a committed gold set, with an optional 1-bit `bitnet.cpp`
local provider and an MCP server. The thesis and roadmap are in
[`docs/strategy.md`](docs/strategy.md); the moat is **corpus + held-out eval +
receipts**, not any single model.

## Where things live (read in this order)

| To understand… | Read |
| --- | --- |
| Strategy, goals, definition-of-done, honest current state | `docs/strategy.md` |
| Dev loop, the change→re-eval→commit-receipt cycle | `CONTRIBUTING.md` |
| How to add a new domain expert end-to-end | `app/experts/README.md` |
| The eval gate, split, and receipts policy | `README.md` (“Eval gate & receipts”), `eval/receipts/README.md` |
| BitNet + DSPy specialization playbook | `docs/specialization.md` |
| Deployment substrates (HF Providers, Modal vLLM, Modal SFT, local BitNet) | `docs/deployment-modal-hf.md` |
| Open follow-up work (the live TODO) | **GitHub issue #19** |

## Non-negotiable invariants (don't violate these)

1. **Truthfulness.** Every public claim (README/docs/comments) must match the
   code. If a feature is designed-for but not wired, say so explicitly. No
   aspirational claims stated as current fact.
2. **Receipts are committed as-is — including losses.** `eval/receipts/*.json`
   records optimizer results; a non-positive delta gets committed, never
   massaged. (The math receipt was −0.13 on a tiny set before the honest +0.18
   on the real split — that history is the point.)
3. **A new capability lands with a gold split + a metric, or it doesn't land.**
   No feature outruns its eval.
4. **The eval is a statistical estimate, not an exact number.** Hosted-LLM output
   isn't bitwise-reproducible; eval is pinned to `temperature=0` and reports a
   95% Wilson interval. Don't trust a single run as ground truth.
5. **Authorization is per-route dependencies** (`app/auth.py`), never path-string
   middleware. **JWT** stays algorithm-pinned with `require=["exp"]`.
6. **Never run untrusted code unsandboxed.** Serving uses the opt-in Deno/Pyodide
   sandbox (`app/dspy_modules/code_module.py`); eval uses the timeout-bounded
   subprocess runner (`tests/eval/exec.py`). Math goes through `safe_math.py`:
   never pass text to `sympify`/`parse_expr`, which are `eval`.
7. **Commit/PR conventions:** branch off `main` (never commit to it directly);
   keep CI green (`lint`, `test`, `build-container`, `security`, `eval`); end
   commits with the `Co-Authored-By` trailer.

## Dev loop

```bash
make install            # uv sync --all-extras + pre-commit
make check              # lint (ruff + mypy) + unit tests (no LM)
make test-eval          # RUN_EVAL=1 — needs an OPENAI_API_KEY
# the CI gate, scored on holdout. --code-metric exec RUNS model-written code locally
# (resource-limited subprocess); drop it for the cheaper substring grader on the `code` set.
uv run python scripts/run_eval.py --domain all --lm openai/gpt-4o-mini --code-metric exec
make optimize-math      # MIPROv2 light → writes eval/receipts/math-miprov2.json
uv run dspy-sme-mcp     # MCP server over stdio ([mcp] extra); --transport streamable-http for HTTP
make demo-offline       # full stack against a stand-in LLM, no keys
```

Python 3.12+, `uv`-managed, single `pyproject.toml` + committed `uv.lock`.
DSPy is pinned `>=3.2.1` (current stable; 3.3 is beta — don't adopt in CI).

## Current state (2026-12-26) & next work

Done and on `main`: the eval gate (50-item holdouts, temp-0, Wilson CIs); a
+0.18 MIPROv2 math gain (one run); per-route auth + JWT hardening; persisted feedback;
MLflow optimizer logging; rate-limited paid endpoints; an MCP server; an
execution-based code-eval harness (foundation); and a substrate-agnostic
deployment story (HF Inference Providers / Modal vLLM / Modal SFT / local
BitNet — all the same `openai/`-style provider slot; see `docs/deployment-modal-hf.md`).

Added in v3.1 (all covered by offline tests; see `tests/test_api_e2e.py`):
token streaming (`/api/v1/query/stream`, SSE); an OpenAI-compatible surface
(`/v1/models`, `/v1/chat/completions`); per-request `max_tokens`/`temperature`/
`top_p` actually applied and real token usage reported; `LMSpec.fallbacks` wired
(`DSPY_LM_<ROLE>_FALLBACKS`); MCP over streamable HTTP; the **CI code gate on
execution grading** over a 20/50 `code_exec` split with verified reference
solutions; an opt-in LLM judge for `general`; opt-in Wilson-lower-bound gating
(`--gate lower`); per-item failures in eval output.

Unreleased since v3.1 (see CHANGELOG): a full audit. It closed a code-execution
hole in the math tools, made settings fail at startup when wrong, shares rate
limits through Redis, made `mypy app` clean and blocking, smoke-tests the image in
CI, and audits `uv.lock` itself.

Not yet measured (no provider key in the session that built them — do not quote
numbers for these until a receipt exists): the `exec` code score, the `needle`
general score, any `judge` score, any `--gate lower` run.

The original issue #19 code checklist (rate limits, 50-item holdouts, sympy
guards, per-route auth, persisted feedback, exact math, dead response cache and
unread settings, exec/needle graders, MLflow, wired fallbacks) is addressed.
Still open from that issue, in rough priority:
- Commit a **receipt for the exec-graded code baseline**, then compile against
  it (`make optimize-code-exec`) — code finally has measurable headroom.
- A **harder `general` gold set**: the questions are closed-book trivia and will
  saturate under any grader, the judge included.
- Make `--gate lower` the default once domains clear thresholds with margin.
- Mount MCP inside the FastAPI app (needs an auth story), `make bitnet-demo` on
  real hardware.
- Prefer **GEPA** over MIPROv2 as gold sets grow (ICLR-2026 SOTA).
- Add the `OPENAI_API_KEY` secret: until then the `eval` job skips and passes, so
  no PR has been scored in CI.
- Repeat the +0.18 math compile over ≥3 seeds; its intervals overlap.

Testing without keys: `tests/conftest.py` provides `mock_lms` / `client`
fixtures built on LiteLLM's `mock_response`, which keep the whole DSPy → LiteLLM
→ adapter path real (streaming and usage included). `make demo-offline` does the
same for a live server via `scripts/fake_llm_server.py`. Neither produces eval
numbers.

To enforce the `eval` required check, a maintainer runs `branch-protection.yml`
(it mutates repo settings + needs `BRANCH_PROTECTION_TOKEN`).

## Key file map

```
app/main.py            FastAPI app + lifespan        app/bootstrap.py   shared expert-service construction
app/auth.py            per-route auth (require_role) app/limiter.py     shared SlowAPI limiter
app/llm.py             per-role LM routing (LiteLLM) app/mcp_server.py  MCP server (dspy-sme-mcp)
app/dspy_modules/      signatures + Modules          app/experts/       API-contract wrappers (+ streaming)
app/dspy_modules/safe_math.py, math_worker.py   math parser + killable workers
app/api/endpoints/     core.py (query/stream/collab) openai_compat.py   /v1 OpenAI-compatible surface
scripts/run_eval.py    the CI eval gate (holdout)    scripts/optimize.py MIPROv2/GEPA + receipts
scripts/bitnet_*.sh    local 1-bit serve/demo        scripts/modal_*.py  Modal vLLM serve + Unsloth SFT
tests/eval/loader.py   committed train/holdout split tests/eval/exec.py  execution-based code grader
tests/eval/judge.py    LLM-as-judge (general)        scripts/fake_llm_server.py  offline stand-in LLM
eval/receipts/         committed optimizer receipts
```
