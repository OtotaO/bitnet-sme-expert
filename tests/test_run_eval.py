"""Smoke tests for ``scripts/run_eval.py``.

We exercise the argparser and the env-var-side-effect of ``_set_per_role_lm``
without actually invoking ``dspy.Evaluate`` (which needs an LM). The full
end-to-end eval lives in ``tests/eval/`` and is gated by ``RUN_EVAL=1``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

# Load scripts/run_eval.py as a module without making `scripts` a package.
SPEC = importlib.util.spec_from_file_location(
    "run_eval",
    Path(__file__).resolve().parent.parent / "scripts" / "run_eval.py",
)
assert SPEC is not None and SPEC.loader is not None
run_eval = importlib.util.module_from_spec(SPEC)
sys.modules["run_eval"] = run_eval
SPEC.loader.exec_module(run_eval)


def test_set_per_role_lm_sets_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DSPY_LM_MATH", raising=False)
    run_eval._set_per_role_lm("math", "openai/gpt-4o-mini")
    import os

    assert os.environ["DSPY_LM_MATH"] == "openai/gpt-4o-mini"


def test_set_per_role_lm_noop_on_blank(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DSPY_LM_CODE", raising=False)
    run_eval._set_per_role_lm("code", None)
    import os

    assert "DSPY_LM_CODE" not in os.environ


def test_default_thresholds_cover_every_domain() -> None:
    assert set(run_eval.DEFAULT_THRESHOLDS) == {"math", "code", "general"}
    assert all(0.0 <= v <= 1.0 for v in run_eval.DEFAULT_THRESHOLDS.values())


def test_build_unknown_domain_raises() -> None:
    with pytest.raises(ValueError, match="unknown domain"):
        run_eval._build("nonsense")


def test_wilson_interval_small_sample() -> None:
    # 31/50 = 0.62 -> Wilson 95% ~ [0.48, 0.74]; much wider than the naive 0.62.
    lo, hi = run_eval.wilson_interval(31, 50)
    assert 0.47 < lo < 0.50
    assert 0.73 < hi < 0.75
    assert lo < 0.62 < hi


def test_wilson_interval_saturated_and_empty() -> None:
    lo, hi = run_eval.wilson_interval(50, 50)
    assert lo > 0.92  # even a perfect score isn't certainty at N=50
    assert hi == 1.0
    assert run_eval.wilson_interval(0, 0) == (0.0, 0.0)


def test_pin_temperature_sets_all_roles(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    for role in run_eval.ROLES:
        monkeypatch.delenv(f"DSPY_LM_{role.upper()}_TEMPERATURE", raising=False)
    run_eval._pin_temperature(0.0)
    assert all(os.environ[f"DSPY_LM_{r.upper()}_TEMPERATURE"] == "0.0" for r in run_eval.ROLES)


def test_build_selects_dataset_per_grader() -> None:
    _, sub_examples, _, sub_label, sub_dataset = run_eval._build("code", "substring")
    _, exec_examples, _, exec_label, exec_dataset = run_eval._build("code", "exec")
    assert (sub_label, sub_dataset) == ("substring", "code")
    assert (exec_label, exec_dataset) == ("exec", "code_exec")
    assert all(hasattr(e, "test") for e in exec_examples)
    assert len(sub_examples) == len(exec_examples) == 50


def _fake_evaluate(per_item_scores: list[float]):
    """A stand-in for ``dspy.Evaluate`` that returns fixed per-item scores."""
    from types import SimpleNamespace

    class FakeEvaluate:
        def __init__(self, devset, **_kwargs) -> None:
            self.devset = devset

        def __call__(self, _program, metric=None):
            return SimpleNamespace(
                results=[
                    (ex, None, score)
                    for ex, score in zip(self.devset, per_item_scores, strict=True)
                ]
            )

    return FakeEvaluate


def test_run_domain_counts_exactly_and_lists_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    scores = [1.0] * 45 + [0.0] * 5
    monkeypatch.setattr(run_eval.dspy, "Evaluate", _fake_evaluate(scores))
    result = run_eval.run_domain("math", threshold=0.6, num_threads=1)
    assert result["successes"] == 45
    assert result["score"] == 0.9
    assert result["passed"] is True
    assert len(result["failures"]) == 5
    assert all(isinstance(f, str) and f for f in result["failures"])


def test_lower_bound_gate_is_stricter_than_point(monkeypatch: pytest.MonkeyPatch) -> None:
    # 31/50 = 0.62 clears a 0.6 threshold on the point estimate, but its Wilson
    # lower bound (~0.48) does not: exactly the case the lower gate exists for.
    scores = [1.0] * 31 + [0.0] * 19
    monkeypatch.setattr(run_eval.dspy, "Evaluate", _fake_evaluate(scores))
    point = run_eval.run_domain("math", threshold=0.6, num_threads=1, gate="point")
    lower = run_eval.run_domain("math", threshold=0.6, num_threads=1, gate="lower")
    assert point["passed"] is True
    assert lower["passed"] is False
    assert lower["ci95"][0] < 0.6 <= lower["score"]


def test_compiled_flag_scores_the_compiled_program(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The README sent people to a command that never loaded compiled programs."""
    import dspy

    class Program(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.predict = dspy.Predict("question -> answer")

    compiled = Program()
    compiled.predict.demos = [{"question": "q", "answer": "a"}]
    compiled.save(str(tmp_path / "math.json"))

    scored: list[Program] = []

    def record(program: Program, *_: object) -> list[object]:
        scored.append(program)
        return []

    monkeypatch.setattr(run_eval, "COMPILED_DIR", tmp_path)
    monkeypatch.setattr(run_eval, "evaluate_items", record)
    monkeypatch.setattr(
        run_eval, "_build", lambda *_: (Program(), [object()], lambda *_: True, "sympy", "math")
    )

    assert run_eval.run_domain("math", 0.5, 1)["program"] == "baseline"
    result = run_eval.run_domain("math", 0.5, 1, compiled=True)
    assert result["program"] == "compiled"
    assert [len(p.predict.demos) for p in scored] == [0, 1]

    with pytest.raises(FileNotFoundError, match=r"optimize\.py"):
        run_eval.run_domain("code", 0.5, 1, compiled=True)


def test_receipt_table_is_not_stale_just_because_a_day_passed(tmp_path: Path) -> None:
    """``--check`` runs in CI; comparing against today's date would fail it daily."""
    from scripts import write_eval_receipt as receipts

    readme = tmp_path / "README.md"
    data = tmp_path / "receipts"
    data.mkdir()
    (data / "math-x.json").write_text('{"domain": "math", "baseline": 0.6}')
    rows = receipts.render_block(receipts._load_receipts(data), "2020-01-01")
    readme.write_text(f"{receipts.BEGIN}\n{rows}\n{receipts.END}\n")
    args = ["--readme", str(readme), "--receipts-dir", str(data), "--check"]
    assert receipts.main(args) == 0

    (data / "math-x.json").write_text('{"domain": "math", "baseline": 0.7}')
    assert receipts.main(args) == 1


def _items(n: int) -> list[object]:
    import dspy

    return [dspy.Example(question=str(i)).with_inputs("question") for i in range(n)]


def test_one_unanswered_item_fails_the_run() -> None:
    """Up to nine provider errors used to be scored as wrong answers."""
    import dspy

    def program(question: str) -> dspy.Prediction:
        if question == "3":
            raise TimeoutError("provider down")
        return dspy.Prediction(answer="ok")

    with pytest.raises(TimeoutError, match="provider down"):
        run_eval.evaluate_items(program, _items(5), lambda *_: 1.0)

    def judge_down(*_: object) -> float:
        raise ConnectionError("judge down")

    with pytest.raises(ConnectionError, match="judge down"):
        run_eval.evaluate_items(lambda **_: dspy.Prediction(), _items(2), judge_down)


def test_unparseable_output_is_a_wrong_answer_not_an_outage() -> None:
    import dspy
    from dspy.utils.exceptions import AdapterParseError
    from pydantic import TypeAdapter

    def program(question: str) -> dspy.Prediction:
        if question == "0":
            raise AdapterParseError(
                "ChatAdapter", dspy.Signature("question -> answer"), "gibberish"
            )
        if question == "1":  # what DSPy raises for `confidence: high`
            TypeAdapter(float).validate_python("high")
        return dspy.Prediction(answer="ok")

    scored = run_eval.evaluate_items(
        program, _items(3), lambda _ex, pred: float(getattr(pred, "answer", "") == "ok")
    )
    assert [score for _example, score in scored] == [0.0, 0.0, 1.0]


def test_eval_never_uses_a_fallback_model(monkeypatch: pytest.MonkeyPatch) -> None:
    from app import llm

    monkeypatch.setenv("DSPY_LM_MATH_FALLBACKS", "openai/stronger")
    for role in run_eval.ROLES:
        monkeypatch.setenv(f"DSPY_LM_{role.upper()}_FALLBACKS", "openai/stronger")
    run_eval.disable_fallbacks()
    assert all(llm._resolve_spec(role).fallbacks == () for role in run_eval.ROLES)
