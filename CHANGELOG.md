# Changelog

All notable changes to this project are documented in this file. The format
is inspired by [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Security
- **A question to the math expert could run code in the server.** The tools passed
  model-written text to `sympy.sympify`, which is `eval`. Expressions now go
  through an allowlisting parser that never evaluates text
  (`app/dspy_modules/safe_math.py`), and sympy runs in worker processes that have
  time, memory and output limits and are killed when they exceed them. Versions up
  to and including 3.1.0 are affected.
- **A short arithmetic question could freeze the server.** `(99999999^5000+1)^(1/2)`
  took the no-LM fast path, which ran sympy in the API process and blocked every
  other request. It now runs in the same killable workers.
- Known-vulnerable locked dependencies upgraded, including starlette, aiohttp,
  pyjwt, litellm, urllib3 and mcp. The security job had been auditing a fresh
  resolve instead of `uv.lock`, so it missed them. Four advisories in orjson and
  pillow have no fix; `scripts/security_audit.sh` records why they do not apply
  here. The audit now runs in `ci.yml` on every PR: GitHub had disabled
  `security.yml` for inactivity, which stopped its PR runs too.
- `scripts/modal_serve.py` never passed `MODEL_NAME` and `API_KEY` into the
  container, so every deployment served the default model with the key
  `local-dev`. **If you deployed it, redeploy.** `API_KEY` is now required.
- Error responses no longer include exception text,
  submitted input, or database driver messages, and query strings are not logged.
- The MCP server no longer returns provider exception text.
- docker-compose publishes its databases on loopback only.

### Breaking
- An unknown `ENVIRONMENT`, an unparseable `RATE_LIMIT`, or (whenever auth is
  enforced) a missing, placeholder or under-32-character `JWT_SECRET_KEY` stops
  startup. `ENVIRONMENT=staging` now enforces auth like production.
- The `finance`, `health` and `legal` domains are gone from the API. No expert
  existed for them; such requests were answered by an unrelated one.
- `/api/v1/feedback` is rate-limited. Provider failures return 502, not 500.
- Settings nothing read are removed: `SECRET_KEY`, `ACCESS_TOKEN_EXPIRE_MINUTES`,
  `DEBUG`, `ENABLE_STRUCTURED_LOGGING`, `ENABLE_METRICS`, `METRICS_PORT`,
  `ENABLE_TRACING`, `SLO_*`, `DATABASE_ECHO`. Leaving them set is harmless.
- Prometheus labels use the route template, so per-URL series disappear.

### Added
- `REQUIRE_AUTH_FOR_QUERIES`: put the question-answering routes behind a token.
- Rate limits shared between workers through `REDIS_URL`, falling back to
  per-process counting if Redis is down. Before, N workers allowed N times the
  limit.
- `/metrics` totals across workers (`PROMETHEUS_MULTIPROC_DIR`, set in the image).
- `CODE_SANDBOX_TIMEOUT_S`: sandboxed snippets that never return are killed.
- The math tools accept Greek and other Unicode symbols, `max`/`min`/`pow`,
  inequalities and special functions, so they can read back most of their own results.
- OpenAI reasoning models (`openai/gpt-5`, `openai/gpt-5.5`, o-series) can serve any role, be evaluated
  and act as GEPA's reflection model. DSPy rejected the settings we passed them.
- The production image honors `PORT`; `make dev` and `make run` honor `.env`.
- `run_eval.py --compiled` scores a compiled program. The documented command for
  that scored the uncompiled one.
- Receipts carry their date and 95% intervals. `optimize.py --auto` applies to GEPA.
- CI starts the built image and queries it, and runs code in the Deno sandbox
  variant; `mypy app` is clean and blocking.

### Fixed
- `DATABASE_URL` in `.env` was ignored, and the documented `postgresql+asyncpg://`
  URL could not work with the synchronous engine. Any Postgres URL now uses
  psycopg 3, and the image includes it.
- `LOG_FORMAT=text` now takes effect.
- RAG: the hybrid query raised on every call, `sources` was never filled, and a
  missing index failed each question instead of disabling retrieval at startup.
  Reranking failed on every query because FlagEmbedding calls an API transformers 5
  removed. Both models now run on sentence-transformers and FlagEmbedding is gone; a
  failing reranker leaves the fused order in place. `build_rag_index.py` honors the
  `RAG_*` settings.
- An eval fails if the provider could not answer every item; up to nine errors were
  scored as wrong answers. Evals also ignore fallback models, whose answers would have
  been recorded under the primary's name. This covers `run_eval.py`, `make test-eval`
  and the before and after scores of `optimize.py`, whose receipts now also count the
  calls that failed during compilation (`compile_lm_errors`).
- `modal_serve.py` pinned a vLLM release that no longer starts with the libraries it
  resolves, and used one GPU of `H100:2`. Now vLLM 0.35.0 and every GPU.
- `bitnet_setup.sh` never downloaded the model and passed upstream a model name it
  rejects.
- The documented `huggingface/auto/<org>/<model>` strings do not work in LiteLLM; use
  `huggingface/<org>/<model>`.
- Fallback models with `@` in their name (`vertex_ai/...@20250514`) were cut in two.
- The image failed to build with `INSTALL_DENO=1`, and answered 500 to everything if
  its command was overridden.
- `/health/ready` counted experts that had failed to start.
- An expert whose compiled program fails to load is rebuilt instead of being left
  half-loaded, and one failing expert no longer hides its error.
- Fine-tuning works with current TRL (`processing_class`).
- The production image could not write its default SQLite file, and either image
  could build with dependencies other than the locked ones.
- The eval job passes only on exit code 0; a crash used to read as a pass.
- `evaluate_expression` (the ReAct math tool) called `.evalf()`, so `1/2 + 1/3`
  and `sqrt(144)` came back as floats. It now returns exact values (`5/6`,
  `12`), matching the fast-path and the simplest-form signature.
- `ENABLE_RATE_LIMITING` was unread, so setting it `false` did not disable the
  limiter. The flag is applied on each request. Paid routes still use
  `RATE_LIMIT` when the flag is on.
- Derivative and series orders above 8 are refused before sympy runs.

### Removed
- Unused dependencies: FlagEmbedding, structlog, passlib, tenacity, aiosqlite, asyncpg,
  python-multipart, respx.
- `docs/coverage-report.md`, an empty template nothing linked to.
- The inert response cache (`app/utils/cache.py`, `POST /cache/clear`,
  `GET /cache/stats`) and settings nothing read: `DEFAULT_MODEL`, `MAX_TOKENS`,
  `TEMPERATURE`, `TOP_P`, `CACHE_TTL`, `ENABLE_CACHING`, `REQUEST_TIMEOUT`.
  Per-request sampling and per-role `DSPY_LM_*` overrides are unchanged.
  **Breaking:** `/cache/clear` and `/cache/stats` are gone. They did not cache
  responses.

## [3.1.0] — 2026-12-09

### Fixed
- **`POST /api/v1/query` and `/api/v1/collaborate` returned 500 on every real
  HTTP request.** SlowAPI requires the Starlette request to be the argument
  literally named `request`; the handlers bound the JSON body to that name.
  Unit tests called the handlers directly and never saw it. Found by the new
  end-to-end tests, which now cover it.
- **Request `max_tokens` / `temperature` / `top_p` were accepted and ignored.**
  They are now applied to the call. They default to "unset" (the expert's
  configured defaults) rather than the old silent `150 / 0.7 / 0.9`.
- **`tokens_used` was always 0.** Responses now report real usage, with a
  prompt/completion split under `metadata.usage`.
- **Code answers could be double-fenced, and non-Python answers were labelled
  `python`.** A fence the model wraps around the `code` field is unwrapped, and
  the response carries the resolved language.
- **General-domain grader false positives.** Needles are matched as words
  (`Ag` no longer matches "image", `6` no longer matches "1600").
- `mypy app` was aborting on a module-mapping error and reporting nothing
  (masked by `continue-on-error`). It runs again; its findings remain advisory.

### Added
- **Token streaming**: `POST /api/v1/query/stream` (Server-Sent Events), built on
  `dspy.streamify`. Deltas are real model tokens for the answer field(s).
- **OpenAI-compatible API**: `GET /v1/models`, `POST /v1/chat/completions`
  (streaming and non-streaming, usage included). Models: `sme-auto`,
  `sme-math`, `sme-code`, `sme-general`. Tested with the official `openai` SDK
  (`tests/test_api_e2e.py`). Tool calls, `n>1`, logprobs and multimodal input are not implemented.
- **Provider fallback chains**: `DSPY_LM_<ROLE>_FALLBACKS=a,b@api_base` wires
  the previously reserved `LMSpec.fallbacks` into LiteLLM's native fallbacks. A
  fallback never inherits the primary's endpoint or key, and is not visible in
  the response's `model` field.
- `run_eval.py` and `optimize.py` now run each domain under its own role LM, as
  serving does. Previously every domain ran on the general-role model, so
  `--lm` only took effect for `general` and a receipt could name a model that
  did not run. (CI passes one `--lm` for all domains, so the model it measures
  is unchanged; each role's own token limit now applies.)
- **MCP over streamable HTTP**: `dspy-sme-mcp --transport streamable-http`
  (loopback by default; no built-in auth).
- **Execution-graded code eval is the CI gate.** `tests/eval/datasets/
  code_exec.{train,holdout}.jsonl` (20 / 50 tasks), each with a reference
  solution that the unit tests verify against its own assertions.
  `run_eval.py --code-metric exec`, `make optimize-code-exec`.
- **LLM-as-judge for `general`** (`--general-metric judge`, `DSPY_LM_JUDGE`),
  opt-in. Fails closed on an unparseable verdict.
- **Wilson-lower-bound gating** (`--gate lower`), opt-in.
- Eval results list the failing holdout items and the grader used; the PR
  comment shows both.
- **Offline end-to-end testing**: `mock_lms` / `client` fixtures (LiteLLM
  `mock_response`, so streaming and usage are exercised for real), and
  `make demo-offline` with `scripts/fake_llm_server.py` for a live server with
  no keys.

### Not yet measured
The new graders were built without access to a provider key. No score is
claimed for the `exec` code grader, the word-anchored general grader, the judge,
or lower-bound gating until a receipt is committed.

### Added (earlier, unreleased)
- **Substrate-agnostic deployment playbook** (`docs/deployment-modal-hf.md`).
  Documents four first-class substrates side by side — HF Inference Providers,
  Modal-hosted vLLM, BitNet local, and frontier APIs — with copy-paste env
  recipes for each. README and `docs/specialization.md` rebalanced to lead
  with "specialize whatever base fits your envelope" instead of BitNet-first.
- **`scripts/modal_serve.py`** — one-file deployment of a vLLM
  OpenAI-compatible endpoint on Modal. Parameterized via env (`MODEL_NAME`,
  `GPU`, `MIN_CONTAINERS`, etc.). Modal Volume caches HF weights across
  cold starts. `make modal-deploy` runs it.
- **`scripts/modal_finetune.py`** — Modal H100 fine-tuning with Unsloth + TRL
  using the same `SFTConfig` shape as `app/services/fine_tuning.py`. Pushes
  the resulting LoRA adapter to a configurable HF repo. `make modal-finetune
  BASE=... DATASET=... OUTPUT=...` runs it.
- **HF Inference Providers support is config-only** — LiteLLM handles
  `huggingface/<provider>/<org>/<model>` natively, so a single `HF_TOKEN` +
  `DSPY_LM_<ROLE>=huggingface/...` is the full integration. Documented
  in `.env.example`.
- **Agentic Hybrid RAG for the GeneralExpert** (opt-in, behind `RAG_ENABLED=1`).
  When the env var is set, `GeneralProgram` switches from `dspy.ChainOfThought`
  to `dspy.ReAct` with a `retrieve(query)` tool backed by
  `LanceDBRetriever`. Stack:
    - **LanceDB** as the embedded vector + FTS store. Native hybrid search
      (dense ANN + BM25) with built-in RRF fusion, first-class multivector
      support for the ColBERT upgrade path.
    - **BGE-M3** as the embedder.
    - **BGE-Reranker-v2-m3** as the cross-encoder rerank stage.
  Pulled via the new `[rag]` optional extra. See `docs/rag.md` for the full
  recipe, env knobs, and the LanceDB-vs-DuckDB tradeoff table.
- **`scripts/build_rag_index.py`** — ingest a directory of `.md`/`.txt`/`.rst`
  files into the LanceDB store with paragraph-based chunking and BGE-M3
  embeddings.
- **Eval-on-demand CI workflow** (`.github/workflows/eval.yml`). Triggered via
  `gh workflow run eval.yml --field domain=<math|code|general|all> --field lm=<...>`,
  it runs `dspy.Evaluate` against the gold JSONL datasets, uploads
  `eval-results.json` + stdout as an artifact, and optionally posts a markdown
  results table to a PR via `--field pr_number=<n>`. Exit code 0 = all
  thresholds met, 1 = regression, 2 = setup error.
- **`scripts/run_eval.py`** — the runner the workflow invokes. Importable so
  the same metric definitions work in pytest (`tests/eval/test_eval.py`) and
  in CI without drift. Emits JSON-per-line per domain to stdout, plus a
  consolidated array via `--output`.

## [3.0.0] - 2026-05-11

### Changed (breaking)
- **Rename**: project is now `dspy-sme-expert`. The previous `bitnet-sme-expert`
  name implied a BitNet-centric system that did not exist.
- **Python**: minimum bumped to 3.12 (was 3.9). `datetime.utcnow()` removed
  throughout — all timestamps are now `datetime.now(UTC)`.
- **Pydantic v2** throughout. `@validator` -> `@field_validator`, `.dict()` ->
  `.model_dump()`, `class Config:` -> `model_config = ConfigDict(...)`.
- **JWT**: `python-jose` (unmaintained, multiple CVEs) replaced with `PyJWT`.
- **Package manager**: single source of truth in `pyproject.toml` with
  `uv.lock`. `requirements.txt` removed.
- **Expert layer**: every expert (`MathExpert`, `CodeExpert`, `GeneralExpert`)
  is now a thin wrapper around a `dspy.Module`. The previous canned-string
  stubs are gone.
- **API routing**: `/api/v1/query` now uses `RouterProgram`
  (`dspy.ChainOfThought("question -> domain, confidence")`) for auto-routing
  instead of hardcoded keyword matching. Explicit `domain=` still wins.

### Added
- **DSPy 3.2** stack: signatures, modules, optimizers.
- **LiteLLM routing** with per-role LM selection via `DSPY_LM_<ROLE>` env
  overrides. OpenAI / Anthropic / Gemini / local OpenAI-compatible servers
  all reachable through the same `dspy.LM` interface.
- **MathProgram** = `dspy.ReAct(SolveMathProblem, tools=[sympy_*])` with a
  deterministic sympy fast-path for trivial expressions (avoids LM round-trips
  on plain arithmetic).
- **CodeProgram** = `dspy.ChainOfThought(GenerateCode)` with language inference.
- **GeneralProgram** = `dspy.ChainOfThought(AnswerGeneralQuestion)`.
- **MLflow autolog** opt-in via `MLFLOW_TRACKING_URI` — traces every module
  call, logs optimizer runs.
- **Eval harness** under `tests/eval/` with gold JSONL datasets for each
  domain. Run with `RUN_EVAL=1`.
- **Optimizer script** at `scripts/optimize.py` — runs baseline -> MIPROv2 or
  GEPA -> persisted to `compiled/<domain>.json`.
- **bitnet.cpp integration** as an optional local provider. `scripts/
  bitnet_setup.sh` builds the included llama-server; configure DSPy to point
  at it with `DSPY_LM_*_API_BASE=http://localhost:8080/v1`.
- **`dspy-sme` CLI** with `serve`, `query`, `optimize` subcommands.
- **uv-based Dockerfile** (multi-stage) and CI workflow.

### Removed
- Hardcoded `BitNetSMEException` references in user-visible places (class
  retained for backwards-compatible imports).
- Broken `pipeline/integrated_training_pipeline` references that prevented
  the previous `app/main.py` from importing.
- `requirements.txt`, black, isort, safety, hadolint pre-commit hooks (all
  superseded by `ruff format` and `pip-audit`).

### Fixed
- `app/main.py` previously did not parse: stray docstring fragment at lines
  5-7, duplicated imports at 10-34, an unbounded `health_check` body that
  bled into orphan Google AI code. The file is now a clean ~150 lines.
- `app/middleware/__init__.py` imported three modules that did not exist.

## [2.0.0] - 2026-04-22

### Added
- Initial v2.0 baseline documented for multi-expert architecture and
  deployment workflows.

[Unreleased]: https://github.com/ototao/bitnet-sme-expert/compare/v3.1.0...HEAD
[3.1.0]: https://github.com/ototao/bitnet-sme-expert/compare/v3.0.0...v3.1.0
[3.0.0]: https://github.com/ototao/bitnet-sme-expert/compare/v2.0.0...v3.0.0
[2.0.0]: https://github.com/ototao/bitnet-sme-expert/releases/tag/v2.0.0
