# dspy-sme-expert

**DSPy-powered multi-expert SME system.** A FastAPI service that routes
questions to domain-specialist `dspy.Module`s (math, code, general), with
LiteLLM provider routing with fallback chains, token streaming, an
**OpenAI-compatible endpoint** and an **MCP server** over the same experts,
MLflow tracing, agentic hybrid RAG, and a `dspy.Evaluate` harness driving
MIPROv2 / GEPA optimization behind a held-out, execution-graded CI gate.

[![Python](https://img.shields.io/badge/Python-3.12%2B-blue?logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-green?logo=fastapi)](https://fastapi.tiangolo.com)
[![DSPy](https://img.shields.io/badge/DSPy-3.2-orange)](https://dspy.ai)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

## Substrate-agnostic by design

The specialization layer (DSPy programs + optional ReAct tools + optional
RAG + compiled prompts) is the constant. The model running underneath is a
config flip. Four substrates are first-class and can be mixed per role via
`DSPY_LM_<ROLE>` env vars:

| Substrate | Best when | Setup |
|---|---|---|
| **HF Inference Providers** | Frontier-grade open weights, zero ops | env vars only |
| **Modal-hosted vLLM** | Specific HF base on a specific GPU, scales to zero | `modal deploy scripts/modal_serve.py` |
| **BitNet (local)** | Laptop latency, sovereign data, $0 marginal cost | `make bitnet-setup && make bitnet-serve` |
| **Frontier APIs** | Max capability, no time to specialize | env vars only |

See **[docs/deployment-modal-hf.md](docs/deployment-modal-hf.md)** for the full
playbook with copy-paste recipes for each. The hybrid sweet spot for most
teams: Router + General on a frontier API, Math + Code on a fine-tuned
Modal-hosted base or BitNet.

---

## What changed in v3.0

| Layer | v2 | v3 |
| --- | --- | --- |
| Expert layer | Hardcoded canned-string stubs | `dspy.Module`s with typed signatures |
| Math | Regex routing + sympy fallback | `dspy.ReAct(SolveMathProblem, tools=[sympy_*])` + deterministic fast-path |
| Code | Pattern matching + template strings | `dspy.ChainOfThought(GenerateCode)` |
| General | Random pick from canned responses | `dspy.ChainOfThought(AnswerGeneralQuestion)` |
| Routing | Hardcoded keyword `if/elif` | `RouterProgram` (`dspy.ChainOfThought`) — optimizable |
| Multi-provider | Three SDKs imported, none called | `dspy.LM` over LiteLLM, per-role model selection |
| Optimization | n/a | `MIPROv2` / `GEPA` via `scripts/optimize.py`, persisted to `compiled/` |
| Observability | structlog + Prometheus | + `mlflow.dspy.autolog()` (OTel traces of module calls) |
| Package mgmt | `requirements.txt` + `pyproject.toml` (drift) | `uv` + single `pyproject.toml` + `uv.lock` |
| Python | 3.9+ | 3.12+ |
| Pydantic | mixed v1/v2 | v2 throughout |
| JWT | `python-jose` (unmaintained) | `PyJWT` |
| BitNet | name only | optional `bitnet.cpp` provider via OpenAI-compatible llama-server |

## Architecture

```mermaid
graph TB
    A[Client] --> B[FastAPI<br/>app.main]
    B --> C[Route: auth + rate limit<br/>per-route dependencies]
    C --> D[ExpertService]
    D --> E[RouterProgram<br/>dspy.ChainOfThought]
    E --> F{domain}
    F -->|math| G[MathExpert<br/>dspy.ReAct + sympy tools]
    F -->|code| H[CodeExpert<br/>dspy.ChainOfThought]
    F -->|general| I[GeneralExpert<br/>dspy.ChainOfThought]
    G --> J[dspy.LM via LiteLLM]
    H --> J
    I --> J
    J -->|OpenAI/Anthropic/Gemini| K[Provider APIs]
    J -->|local bitnet.cpp| L[llama-server :8080]
    J -.->|autolog| M[MLflow<br/>traces + optimizer runs]
```

## Quickstart

> **Naming:** the GitHub repository is `bitnet-sme-expert` (a historical name from
> the v2 era); the Python package, CLI, and import path are all `dspy-sme-expert`
> / `dspy_sme`. Same project — the repo just wasn't renamed.

```bash
# 0. Clone.
git clone https://github.com/OtotaO/bitnet-sme-expert.git
cd bitnet-sme-expert

# 1. Get uv if you don't already have it.
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Install everything.
uv sync --all-extras

# 3. Configure providers.
cp .env.example .env
$EDITOR .env   # at minimum set OPENAI_API_KEY (or override DSPY_LM_*)

# 4. Run.
uv run uvicorn app.main:app --reload
# -> http://localhost:8000/docs
```

One-shot query without spinning up the server:

```bash
uv run dspy-sme query "What is the derivative of x^3 + 2x?" --domain math
```

No provider key yet? `make demo-offline` runs the whole service against a
stand-in LLM (`scripts/fake_llm_server.py`). The answers are placeholders, but
routing, streaming, token accounting and the OpenAI-compatible API all run for
real — useful for integration work. (To exercise a fallback chain by hand, the
stand-in server fails any model named `...always-fails`.)

## Use it from any OpenAI client

The experts are served as OpenAI "models", so anything that speaks the OpenAI
API (the `openai` SDK, LiteLLM, Open WebUI, an IDE plugin, another DSPy program)
can use them by changing `base_url`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
stream = client.chat.completions.create(
    model="sme-auto",  # or sme-math / sme-code / sme-general
    messages=[{"role": "user", "content": "Integrate x * e^x"}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="")
```

`sme-auto` routes with the DSPy router; the others pin a domain. Scope, stated
plainly: text chat completions (streaming and non-streaming) with token usage.
Tool calls, `n > 1`, logprobs and multimodal parts are not implemented, and
because each expert is a single-question program, a multi-turn `messages` array
is folded into one prompt (system text and earlier turns become context for the
last user message) rather than run as a native chat loop.

The native API streams too: `POST /api/v1/query/stream` returns Server-Sent
Events (`meta` → `delta`… → `done`), where the deltas are real model tokens for
the answer field, not a buffered reply cut into pieces. `done` carries the
authoritative full response. Unlike the non-streaming path, a completion that
cannot be parsed (for example one cut off by a very small `max_tokens`) ends
the stream with an `error` event rather than being retried.

## Optimization loop

```bash
# Baseline + MIPROv2 light compile (saves to compiled/math.json)
make optimize-math

# Or use GEPA for reflection-based prompt evolution
make optimize-math-gepa
```

`MIPROv2 (auto=light)` is a solid default for our small (~50-example) train sets
and is what produced the committed +0.18 on math. For instruction-heavy gains,
**GEPA** (reflective prompt evolution, an ICLR 2026 result reported to beat
MIPROv2 by >10% on such tasks) is the stronger lever and is worth preferring as
the gold sets grow — especially if you have its metric return short natural-language
feedback, which is where its edge comes from.

Compiled programs are loaded automatically at startup. The eval scores the
program as written unless you ask for the compiled one:

```bash
uv run python scripts/run_eval.py --domain math --lm openai/gpt-4o-mini --compiled
```

`compiled/` is gitignored, so it is not in the Docker image either: mount it at
`/app/compiled`.

## Eval gate & receipts

The gold sets ship as a committed **train/holdout split** so a reported score
can't be an overfit-to-the-eval-set artifact (`tests/eval/loader.py`):

| Domain | Train | Holdout | Pass threshold (holdout) |
| --- | ---: | ---: | ---: |
| math | 50 | 50 | 0.60 |
| code (`substring` grader) | 50 | 50 | 0.60 |
| code (`exec` grader, `code_exec` set) | 20 | 50 | 0.60 |
| general | 50 | 50 | 0.70 |

`scripts/optimize.py` compiles on `train` and scores on `holdout`, writing a
dated receipt to `eval/receipts/<domain>-<optimizer>.json` (baseline, compiled,
delta, 95% intervals, LM, split sizes). The `Eval` workflow runs
`scripts/run_eval.py` against the holdout set on every PR to `main` (see
`.github/workflows/eval.yml`), **if the repository has an `OPENAI_API_KEY`
secret; without one it skips and passes**, so a green check alone does not mean a
score was measured. Eval is pinned to `temperature=0`, which reduces run-to-run
noise but does not make a hosted model deterministic.

**Graders.** Each domain has a cheap deterministic grader and, where that one is
too lenient, a stricter one:

| Domain | Default grader | Stricter grader |
| --- | --- | --- |
| math | sympy equality with the gold answer | — |
| code | `substring`: required tokens appear in the code | `--code-metric exec`: **run** the generated code against committed assertions (`tests/eval/exec.py`) |
| general | `needle`: a gold term appears as a word | `--general-metric judge`: LLM-as-judge (`tests/eval/judge.py`, `DSPY_LM_JUDGE`) |

The CI gate grades **code by execution**: 50 held-out tasks (algorithms, parsing,
small classes, edge cases), each with a reference solution that the unit tests
verify against its own assertions, so a bad gold test can't silently cap the
score. `exec` runs model-written code on the machine doing the eval, which is
why it is an explicit flag locally rather than the default. The child process
gets a timeout, rlimits, its own process group and a minimal environment, and —
where unprivileged namespaces are available — its own PID, network and user
namespaces. Where they are not, it is an ordinary process of the same user:
the minimal environment is hygiene, not a security boundary, and the code
could reach the network or the parent's `/proc` environment. Treat it as
suitable for a model's output on committed prompts, not for hostile code.

`--gate lower` gates on the 95% Wilson **lower bound** instead of the point
estimate. It is opt-in because at N=50 the interval is wide (0.62 has a lower
bound of 0.48); use it once a domain clears its threshold with room to spare.
Every result also lists which holdout items failed, so a regression is
debuggable from the CI artifact without re-running the eval.

### Committed receipts (`openai/gpt-4o-mini`, temp 0, 2026-06-04)

Baseline holdout scores (no compiled program loaded), on the 50-item holdouts:

| Domain | N (holdout) | Score | Threshold | Pass |
| --- | ---: | ---: | ---: | :---: |
| math | 50 | 0.62 | 0.60 | ✅ |
| code | 50 | 1.00 | 0.60 | ✅ |
| general | 50 | 1.00 | 0.70 | ✅ |

Math sits just above its threshold on the harder 50-item set (it scored 0.73 on
the earlier easy 15), so the gate genuinely bites. Code and general saturate at
1.00 here — these rows were measured with the lenient substring graders, which
is exactly why the stricter graders above exist; they are not evidence the
models are perfect.

> **What has and hasn't been measured.** The table above predates the `exec`
> code grader and the word-anchored `needle` grader (which no longer counts
> `Ag` inside "image" as a hit). Neither has a recorded score: no provider key was
> available when they were added, and none is claimed here until a receipt is
> committed. The `judge` grader and `--gate
> lower` are implemented and unit-tested offline but have no recorded run yet.
> General will likely still saturate under any grader: its questions are
> closed-book trivia, so the fix there is a harder gold set, not a better judge.

MIPROv2 (`auto=light`) compile — math (`eval/receipts/math-miprov2.json`):

| Domain | Baseline | Compiled | Delta |
| --- | ---: | ---: | ---: |
| math | 0.62 | 0.80 | **+0.18** |

A **+0.18 gain in one run** on the held-out set (50 train / 50 holdout,
`gpt-4o-mini`, temp 0). At N=50 the 95% intervals, 0.48–0.74 and 0.67–0.89,
overlap, and it has not been repeated with other seeds: promising, not settled.
The first committed receipt for this domain was a **−0.13** on the earlier
15-item holdout, where a swing that size is two questions. It stood until the
larger measurement replaced it, and remains in git history.
`code` and `general` were not compiled: their substring metrics saturated the
holdout at 1.00, leaving no measurable headroom. Code now has that headroom to
measure — `make optimize-code-exec` compiles against the execution grader.

#### Auto-generated receipt table

The table below is regenerated by `scripts/write_eval_receipt.py` from the JSON
receipts under `eval/receipts/`. **Do not hand-edit between the markers** — run
`make eval-receipt` (or the script directly) after a new receipt lands. Until a
new receipt is produced, the block shows a clearly-labelled placeholder.

<!-- BEGIN:EVAL_RECEIPT -->
Generated by `scripts/write_eval_receipt.py` on 2026-06-06 from `eval/receipts/`. Numbers are copied verbatim from the JSON receipts; this table never invents values.

| Domain | Optimizer | LM | Baseline | Optimized | Delta | N (holdout) | Receipt |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| math | miprov2 | openai/gpt-4o-mini | 0.62 | 0.80 | 0.18 | 50 | `math-miprov2.json` |
<!-- END:EVAL_RECEIPT -->

## Picking a substrate

The full comparison + copy-paste recipes live in **[docs/deployment-modal-hf.md](docs/deployment-modal-hf.md)**.
The 30-second version:

**HF Inference Providers** — zero ops, frontier open weights, billed via HF:

```bash
export HF_TOKEN=hf_...
export DSPY_LM_GENERAL="huggingface/meta-llama/Llama-3.3-70B-Instruct"
```

**Modal-hosted vLLM** — specific HF base on a specific GPU, scales to zero:

```bash
export MODEL_NAME="Qwen/Qwen2.5-Coder-32B-Instruct"
export API_KEY="$(openssl rand -hex 16)"   # required; clients must send it
modal deploy scripts/modal_serve.py
export DSPY_LM_CODE="openai/Qwen/Qwen2.5-Coder-32B-Instruct"
export DSPY_LM_CODE_API_BASE="https://<workspace>--dspy-sme-vllm-serve.modal.run/v1"
# API_KEY_ENV names the env var holding the key (app/llm.py reads it indirectly):
export DSPY_LM_CODE_API_KEY_ENV="MODAL_VLLM_KEY"
export MODAL_VLLM_KEY="$API_KEY"
```

**Modal-hosted fine-tuning** — Unsloth + TRL on H100, adapter pushed to HF Hub
(merge it into the base before serving; see the deployment guide):

```bash
modal run scripts/modal_finetune.py::train \
    --base-model meta-llama/Llama-3.3-70B-Instruct \
    --dataset-repo your-org/your-domain-sft \
    --output-repo your-org/llama-3.3-70b-domain-lora
```

**BitNet (local)** — laptop latency, sovereign, $0 marginal cost. See the
detailed section below.

## Optional: local inference with `bitnet.cpp`

`bitnet.cpp` ships an OpenAI-compatible `llama-server` (built during its
`setup_env.py` cmake step). Wire it up as any other `dspy.LM`:

```bash
# One-time: clone, build, download the b1.58 2B 4T model (~3 GB)
make bitnet-setup

# Serve it locally on :8080
make bitnet-serve

# Tell DSPy to use it for the math expert
export DSPY_LM_MATH="openai/bitnet"
export DSPY_LM_MATH_API_BASE="http://localhost:8080/v1"
export DSPY_LM_MATH_API_KEY_ENV="BITNET_DUMMY_KEY"
export BITNET_DUMMY_KEY="local"
```

The 2B-4T BitNet model is a useful local fallback for PII-sensitive or offline
workloads. Its real edge is **footprint and energy**, not raw quality: ~0.4 GB
non-embedding memory and ~10× lower energy than comparable fp16 small models, at
competitive-but-not-superior ~2B quality (it trails Qwen2.5-1.5B on MMLU).
Throughput is hardware-dependent — measure it on your own box:

```bash
make bitnet-demo   # sends a fixed prompt through the DSPy path, prints
                   # measured tok/s, writes eval/receipts/bitnet-<date>.txt
```

(Microsoft's model card reports ~29 ms/token CPU decode latency for the
b1.58-2B-4T model via `bitnet.cpp` — the `transformers` path gets none of that
speedup. The widely-quoted "5-7 tok/s" figure is the **100B** BitNet, not this
2B model. This repo ships no measured figure of its own until `make bitnet-demo`
produces one. If you want a larger local ecosystem, a Q4 Qwen3-1.7B / Gemma-3-1B
on llama.cpp drops into the same `openai/`-compatible provider slot.)

## Observability

`/metrics` serves Prometheus metrics. With several workers, each scrape reaches
only one of them unless `PROMETHEUS_MULTIPROC_DIR` names an empty directory they
can share; the production image sets it.

Set `MLFLOW_TRACKING_URI` (or run `docker compose up mlflow`) to enable
`mlflow.dspy.autolog()`. Every module call at serve/eval time produces an
OpenTelemetry span you can inspect in the MLflow UI.

When `MLFLOW_TRACKING_URI` is set, `scripts/optimize.py` also logs each optimizer
run as an MLflow run — params plus the baseline/optimized/delta metrics, with the
committed receipt attached as an artifact — so compiled programs are A/B-comparable
in the UI. The committed receipts under `eval/receipts/` remain the source of
truth regardless of whether MLflow is configured.

## API

| Method | Path | Description |
| --- | --- | --- |
| GET  | `/health`, `/health/live`, `/health/ready` | Probes |
| GET  | `/metrics` | Prometheus scrape endpoint |
| GET  | `/api/v1/experts` | List registered experts |
| POST | `/api/v1/query` | Route a question (auto or `domain=...`) |
| POST | `/api/v1/query/stream` | Same, streamed as Server-Sent Events |
| POST | `/api/v1/collaborate` | Fan out to several experts in parallel |
| POST | `/api/v1/feedback` | Submit feedback on a previous query (persisted, keyed by `query_id`) |
| GET  | `/v1/models` | OpenAI-compatible: the experts as models |
| POST | `/v1/chat/completions` | OpenAI-compatible chat completions (streaming supported) |
| POST | `/api/v1/fine-tune` | Kick off a fine-tuning job (experimental; admin-gated) |
| GET  | `/api/v1/training/status/{job_id}` | Fine-tuning job status (experimental) |
| GET  | `/api/v1/training/jobs` | List fine-tuning jobs (experimental) |

`POST /api/v1/query`, `/api/v1/query/stream`, `/api/v1/collaborate`,
`/api/v1/feedback` and `POST /v1/chat/completions` each allow `RATE_LIMIT`
(default `100/minute`) per client IP. `GET /health` is `60/minute`.
`ENABLE_RATE_LIMITING=false` turns those limits off. The other routes are not
rate-limited. Two deployment notes: without `REDIS_URL` every worker process
counts separately, and behind a reverse proxy uvicorn needs
`FORWARDED_ALLOW_IPS` set to the proxy's address, or all clients look like one.

**Authentication.** Fine-tuning routes require a role (`admin` to start a job,
`admin` or `operator` to read status). The question-answering routes are open
unless `REQUIRE_AUTH_FOR_QUERIES=true`, which then requires a bearer token (an
HS256 JWT signed with `JWT_SECRET_KEY`, with `exp`). `ENVIRONMENT=staging` and
`production` always enforce roles and refuse to start with a missing, placeholder
or short secret. Everything is configured by environment variables; see
[`.env.example`](.env.example) and
[`.env.production.example`](.env.production.example).

Interactive docs at `/docs` (Swagger) and `/redoc`.

`max_tokens`, `temperature` and `top_p` on a request are applied to that call;
omit them to use the expert's configured defaults. `max_tokens` is approximate:
the experts produce structured completions (reasoning plus the answer), so the
provider cap is your value plus a fixed 512-token reserve, to keep a small cap
from cutting the completion off before the answer. The overrides are ignored for
reasoning models, whose token and temperature settings the provider fixes. Responses report real token
usage (`tokens_used`, and `metadata.usage` split into prompt/completion). An
answer served from the deterministic math fast-path or from DSPy's cache
reports 0 tokens, because none were spent.

### Provider fallbacks

Each role can name an ordered fallback chain, tried when the primary model
errors (outage, rate limit, bad key):

```bash
DSPY_LM_GENERAL=openai/gpt-4o-mini
DSPY_LM_GENERAL_FALLBACKS=anthropic/claude-haiku-4-5-20251001,gemini/gemini-2.5-flash
```

This uses LiteLLM's native `fallbacks`, so it applies to streaming too. Each
entry is `model` or `model@api_base`. A fallback never inherits the primary's
`API_BASE` or API key; its key comes from that provider's usual environment
variable. Two things to know: the `model` field in a response always names the
configured primary, so a fallback is **not** visible in the response (check the
logs or MLflow traces), and eval receipts are per-model — an answer served by a
fallback is not covered by the primary's receipt.

## MCP server

The experts are also exposed over the [Model Context Protocol](https://modelcontextprotocol.io)
so any MCP host (Claude Desktop, IDEs, agent runtimes) can route questions to
them. Built on the official `mcp` SDK; install the extra and run over stdio, or
over streamable HTTP for remote clients:

```bash
uv sync --inexact --extra mcp
uv run dspy-sme-mcp                                # stdio (local hosts)
uv run dspy-sme-mcp --transport streamable-http    # http://127.0.0.1:8765/mcp
```

The HTTP transport has no authentication of its own and binds to loopback by
default; put it behind an authenticating proxy before exposing it. Requests
with a non-loopback `Host` header are rejected unless you pass
`--allowed-host <host>:*` (binding `--host 0.0.0.0` alone does not open it up).

Tools: `ask_expert(question, domain?)` (auto-routes when `domain` is omitted)
and `list_experts()`. The same DSPy programs back both the HTTP API and the MCP
tools (shared `app/bootstrap.py`).

## Project layout

```
app/
├── main.py                  FastAPI app + lifespan
├── cli.py                   `dspy-sme` console script
├── mcp_server.py            `dspy-sme-mcp` — MCP server over the experts ([mcp] extra)
├── bootstrap.py             Shared expert-service construction (app + MCP)
├── auth.py                  Per-route auth dependencies (require_role)
├── limiter.py               Shared SlowAPI limiter
├── llm.py                   DSPy LM configuration (LiteLLM + MLflow)
├── config.py                Settings (Pydantic v2)
├── observability.py         JSON logging + Prometheus metrics
├── dspy_modules/            Signatures + Modules (the model code)
│   ├── signatures.py
│   ├── router.py
│   ├── math_module.py
│   ├── safe_math.py         Expression parser + sympy operations (never `eval`)
│   ├── math_worker.py       Killable subprocesses that run them
│   ├── code_module.py
│   └── general_module.py
├── experts/                 Thin wrappers exposing the API contract (see experts/README.md)
├── services/                ExpertService (routing, collaborate, fine-tuning)
├── api/endpoints/           FastAPI routes (core + fine_tuning)
├── middleware/              Request logging, errors (auth is per-route, see auth.py)
├── schemas/                 Pydantic v2 request/response models
├── models/                  Abstract expert base, training + feedback ORM models
├── retrieval/               Optional hybrid RAG (LanceDB + BGE), [rag] extra
├── core/                    Exceptions and shared internals
├── database.py              Engine + session bootstrap
└── ...
scripts/
├── optimize.py              MIPROv2 / GEPA compile pipeline (writes eval/receipts/)
├── run_eval.py              Holdout eval runner (the CI gate)
├── bitnet_setup.sh          Build bitnet.cpp + pull the model
├── bitnet_serve.sh          Run the llama-server
└── bitnet_demo.sh           Measure local tok/s (writes a receipt)
tests/
├── test_*.py                Unit and end-to-end tests (no provider key needed)
└── eval/                    loader (train/holdout split) + gold sets + metrics (RUN_EVAL=1)
eval/receipts/               Committed optimizer/throughput receipts
compiled/                    Optimized programs land here (gitignored)
```

## Docs

- [`AGENTS.md`](AGENTS.md) — orientation for AI/agent sessions: invariants, dev loop, where open work is tracked. Read this first if you're picking up the project.
- [`docs/strategy.md`](docs/strategy.md) — strategy, goals, outcomes, and honest current state.
- [`docs/specialization.md`](docs/specialization.md) — the BitNet + DSPy specialization playbook.
- [`docs/deployment-modal-hf.md`](docs/deployment-modal-hf.md) — deployment substrates (HF Providers, Modal vLLM/SFT, local BitNet).
- [`app/experts/README.md`](app/experts/README.md) — how to add a new domain expert end to end.
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — dev loop, the eval/optimize cycle, and the receipts policy.

## Development

```bash
make install      # uv sync --all-extras
make test         # unit tests (no LM)
make test-eval    # eval tests (requires provider keys, RUN_EVAL=1)
make lint         # ruff + mypy
make format       # ruff format + fix
make build        # docker build (production target)
```

## License

MIT. See `LICENSE`.
