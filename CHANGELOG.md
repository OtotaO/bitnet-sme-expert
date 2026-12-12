# Changelog

All notable changes to this project are documented in this file. The format
is inspired by [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- `evaluate_expression` (the ReAct math tool) called `.evalf()`, so `1/2 + 1/3`
  and `sqrt(144)` came back as floats. It now returns exact values (`5/6`,
  `12`), matching the fast-path and the simplest-form signature.
- `ENABLE_RATE_LIMITING` was unread, so setting it `false` did not disable the
  limiter. The flag is applied on each request. Paid routes still use
  `RATE_LIMIT` when the flag is on.
- Derivative and series orders above 8 are refused before sympy runs. A series
  order of 30 on `exp(sin(x))` does not finish, and that worker thread cannot
  be killed. The math grader refuses the same unbounded expressions the serving
  guard does, instead of `sympify`-ing them.

### Removed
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
  `DSPY_LM_<ROLE>=huggingface/auto/...` is the full integration. Documented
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
