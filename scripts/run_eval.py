"""Run ``dspy.Evaluate`` against the gold datasets and emit JSON results.

Designed to be invoked from CI (``.github/workflows/eval.yml``) with a domain
selector and a LiteLLM model string. Each domain's result is printed as one
JSON object on its own line on stdout, so the workflow can parse the output
without re-running pytest or scraping logs:

    {"domain": "math", "split": "holdout", "metric": "sympy-equal", "n": 50,
     "successes": 40, "score": 0.8, "ci95": [0.67, 0.89], "threshold": 0.6,
     "gate": "point", "passed": true, "failures": [...]}

Graders (see ``tests/eval/``):

* ``--code-metric substring`` (default) checks the code for required tokens;
  ``exec`` *runs* the generated code against committed assertions on the
  ``code_exec`` holdout. ``exec`` executes model-written code in a resource-
  limited subprocess on this machine, which is why it is an explicit opt-in.
* ``--general-metric needle`` (default) matches gold needles as words;
  ``judge`` asks an LLM judge (``DSPY_LM_JUDGE``).
* ``--compiled`` scores ``compiled/<domain>.json`` (what a server with that file
  serves) instead of the program as written. CI scores the latter.
* ``--gate point`` (default) passes when the score meets the threshold;
  ``lower`` requires the 95% Wilson *lower bound* to meet it — the honest gate
  when you can afford the larger N it needs.

Exit status:
* 0 — every selected domain met its threshold
* 1 — one or more domains were below threshold (regression)
* 2 — invocation / setup error (bad domain name, missing dataset, LM error)

The script reuses the metrics defined in ``tests/eval/test_eval.py`` so the
in-CI score uses the same yardstick as the pytest gate.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

import dspy
from dspy.utils.exceptions import AdapterParseError

# Make `app.*` and `tests.eval.*` importable when run from repo root.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.dspy_modules import CodeProgram, GeneralProgram, MathProgram
from app.llm import ROLES, configure_dspy, get_lm
from tests.eval.exec import code_exec_metric
from tests.eval.judge import general_judge_metric
from tests.eval.loader import DOMAIN_INPUTS, load_split
from tests.eval.test_eval import code_metric, general_metric, math_metric

logger = logging.getLogger("eval_runner")
DEFAULT_THRESHOLDS = {"math": 0.6, "code": 0.6, "general": 0.7}

# Programs and metrics per domain. The gold examples come from the *holdout*
# split (see tests/eval/loader.py) — the optimizer only ever trains on `train`,
# so scoring on `holdout` is the honest, un-overfit number we gate on.
_PROGRAMS: dict[str, type[dspy.Module]] = {
    "math": MathProgram,
    "code": CodeProgram,
    "general": GeneralProgram,
}
# (dataset, metric, label) per domain and grader choice.
_GRADERS: dict[str, dict[str, tuple[str, Callable[..., float], str]]] = {
    "math": {"default": ("math", math_metric, "sympy-equal")},
    "code": {
        "substring": ("code", code_metric, "substring"),
        "exec": ("code_exec", code_exec_metric, "exec"),
    },
    "general": {
        "needle": ("general", general_metric, "needle"),
        "judge": ("general", general_judge_metric, "llm-judge"),
    },
}
_DEFAULT_GRADER = {"math": "default", "code": "substring", "general": "needle"}


def _build(
    domain: str, grader: str | None = None
) -> tuple[dspy.Module, list[dspy.Example], Callable[..., float], str, str]:
    """Return ``(program, holdout examples, metric, metric label, dataset)``."""
    if domain not in _PROGRAMS:
        raise ValueError(f"unknown domain: {domain}")
    dataset, metric, label = _GRADERS[domain][grader or _DEFAULT_GRADER[domain]]
    return _PROGRAMS[domain](), load_split(dataset, "holdout"), metric, label, dataset


def _set_per_role_lm(domain: str, lm: str | None) -> None:
    """Override the role-specific LM via the same env vars ``app/llm.py`` reads."""
    if not lm:
        return
    role = domain.upper()
    os.environ[f"DSPY_LM_{role}"] = lm
    # Inherit base_url / api_key envs from the caller if set.


def _pin_temperature(temperature: float) -> None:
    """Pin every role's sampling temperature to reduce run-to-run noise.

    Each domain is evaluated under its own role LM (as in serving); the judge
    role is pinned too so a judged score does not add sampling noise.
    """
    for role in ROLES:
        os.environ[f"DSPY_LM_{role.upper()}_TEMPERATURE"] = str(temperature)


def disable_fallbacks() -> None:
    """Score one model. A fallback that quietly answers for it would be recorded
    under its name."""
    for role in ROLES:
        os.environ[f"DSPY_LM_{role.upper()}_FALLBACKS"] = ""


def evaluate_items(
    program: Callable[..., dspy.Prediction],
    examples: list[dspy.Example],
    metric: Callable[..., float],
    num_threads: int = 4,
) -> list[tuple[dspy.Example, float]]:
    """``(example, score)`` per item; raises if any item could not be answered.

    ``dspy.Evaluate`` scores an exception as a wrong answer and tolerates nine of
    them, so an outage or a rate limit would read as a worse model. Only output the
    adapter cannot parse is the model's own failure, and scores 0.
    """
    errors: list[Exception] = []

    def answer(**inputs: object) -> dspy.Prediction:
        try:
            return program(**inputs)
        except AdapterParseError:
            return dspy.Prediction()
        except Exception as exc:
            errors.append(exc)
            raise

    def grade(example: dspy.Example, prediction: dspy.Prediction, *_: object) -> float:
        try:
            return metric(example, prediction)
        except Exception as exc:  # e.g. the judge model is unreachable
            errors.append(exc)
            raise

    evaluator = dspy.Evaluate(
        devset=examples, num_threads=num_threads, display_progress=False, max_errors=1
    )
    try:
        outcome = evaluator(answer, metric=grade)
    except Exception as exc:
        raise (errors[0] if errors else exc) from None
    return [(example, float(score or 0.0)) for example, _prediction, score in outcome.results]


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial pass-rate.

    Used instead of the normal/Wald approximation, which severely understates
    uncertainty at small N and near 0/1 (see Bowyer et al., ICML 2025, "Don't
    Use the CLT in LLM Evals With Fewer Than a Few Hundred Datapoints"). At our
    N=50 holdouts the Wald interval would look misleadingly tight. Zero new
    dependencies — it's a closed form.
    """
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z * ((p * (1 - p) / n + z**2 / (4 * n**2)) ** 0.5)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


MAX_REPORTED_FAILURES = 25
COMPILED_DIR = REPO_ROOT / "compiled"


def run_domain(
    domain: str,
    threshold: float,
    num_threads: int,
    *,
    grader: str | None = None,
    gate: str = "point",
    compiled: bool = False,
) -> dict[str, object]:
    program, examples, metric, label, dataset = _build(domain, grader)
    if compiled:
        path = COMPILED_DIR / f"{domain}.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} does not exist; run scripts/optimize.py first")
        program.load(str(path))
    n = len(examples)
    # Run under the domain's own role LM, exactly as serving does. Without this
    # every domain would silently run on the ambient (general-role) model and
    # `--lm` would only take effect for `general`.
    lm = get_lm(domain)
    with dspy.context(lm=lm):
        scored = evaluate_items(program, examples, metric, num_threads)
    # Count from the per-item results rather than back-deriving from the rounded
    # percentage; every metric here is 0/1 per item.
    successes = sum(1 for _example, s in scored if s >= 1.0)
    score = successes / n if n else 0.0
    lo, hi = wilson_interval(successes, n)
    inputs = DOMAIN_INPUTS[dataset]
    failures = [str(getattr(example, inputs[0], ""))[:160] for example, s in scored if s < 1.0]
    gated_value = lo if gate == "lower" else score
    return {
        "domain": domain,
        "split": "holdout",
        "dataset": dataset,
        "program": "compiled" if compiled else "baseline",
        "metric": label,
        "lm": getattr(lm, "model", "unknown"),
        "n": n,
        "successes": successes,
        "score": round(score, 4),
        # 95% Wilson interval. With --gate point the gate is on the point
        # estimate and this is context; with --gate lower the gate is on ci95[0].
        "ci95": [round(lo, 4), round(hi, 4)],
        "threshold": threshold,
        "gate": gate,
        "passed": gated_value >= threshold,
        # Which items failed (inputs only, truncated) — so a regression is
        # debuggable from the CI artifact without re-running the eval.
        "failures": failures[:MAX_REPORTED_FAILURES],
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--domain",
        choices=[*_PROGRAMS, "all"],
        default="all",
        help="Which domain to evaluate. 'all' runs every gold dataset.",
    )
    parser.add_argument(
        "--lm",
        default=None,
        help="LiteLLM model string applied to the selected domain(s) via DSPY_LM_<ROLE>.",
    )
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override the per-domain pass threshold (defaults: math/code=0.6, general=0.7).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to also write the full results array as JSON.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature pinned to reduce run-to-run noise (default 0.0).",
    )
    parser.add_argument(
        "--code-metric",
        choices=sorted(_GRADERS["code"]),
        default=_DEFAULT_GRADER["code"],
        help="'exec' runs the generated code against assertions (executes model-written code).",
    )
    parser.add_argument(
        "--general-metric",
        choices=sorted(_GRADERS["general"]),
        default=_DEFAULT_GRADER["general"],
        help="'judge' grades with an LLM judge (DSPY_LM_JUDGE) instead of needle matching.",
    )
    parser.add_argument(
        "--gate",
        choices=["point", "lower"],
        default="point",
        help="Gate on the point estimate, or on the 95%% Wilson lower bound.",
    )
    parser.add_argument(
        "--compiled",
        action="store_true",
        help="Score compiled/<domain>.json instead of the uncompiled program.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    graders = {"code": args.code_metric, "general": args.general_metric}

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    domains = list(_PROGRAMS) if args.domain == "all" else [args.domain]
    for d in domains:
        _set_per_role_lm(d, args.lm)
    _pin_temperature(args.temperature)
    disable_fallbacks()
    configure_dspy(enable_mlflow=bool(os.environ.get("MLFLOW_TRACKING_URI")))

    results: list[dict[str, object]] = []
    setup_failed = False
    for domain in domains:
        threshold = args.threshold if args.threshold is not None else DEFAULT_THRESHOLDS[domain]
        try:
            result = run_domain(
                domain,
                threshold=threshold,
                num_threads=args.num_threads,
                grader=graders.get(domain),
                gate=args.gate,
                compiled=args.compiled,
            )
        except Exception as exc:
            result = {
                "domain": domain,
                "n": 0,
                "score": 0.0,
                "threshold": threshold,
                "passed": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
            setup_failed = True
        results.append(result)
        print(json.dumps(result), flush=True)

    if args.output:
        args.output.write_text(json.dumps(results, indent=2))

    if setup_failed:
        return 2
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
