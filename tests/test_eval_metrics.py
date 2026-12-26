"""Offline tests for the eval graders (no provider calls)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import dspy
import pytest

from tests.eval import judge
from tests.eval.test_eval import general_metric, needle_in


@pytest.mark.parametrize(
    ("needle", "text", "expected"),
    [
        # Short symbols: whole-token and case-sensitive.
        ("Ag", "The symbol for silver is Ag.", True),
        ("Ag", "Silver has a shiny image.", False),
        ("Ag", "Long ago, silver was money.", False),
        ("Ca", "It is called calcium because of lime.", False),
        ("Ca", "Calcium (Ca) is element 20.", True),
        ("Sn", "Tin melts like snow.", False),
        # Short lowercase needles stay case-insensitive.
        ("atp", "The cell's energy currency is ATP.", True),
        # Numbers: whole numbers only, not digits inside other numbers.
        ("6", "There are 6 sides.", True),
        ("6", "It was founded in 1600.", False),
        ("6", "About 6.5 million.", False),
        ("1945", "The war ended in 1945.", True),
        ("5,040", "7! equals 5,040.", True),
        ("3.14", "Pi is about 3.14159.", False),
        ("3.14", "Pi is roughly 3.14.", True),
        # Longer needles: word-start anchored, stems allowed, case-insensitive.
        ("Antarctic", "It is Antarctica.", True),
        ("mitochond", "The mitochondria.", True),
        ("Tolstoy", "leo tolstoy's novel", True),
        ("liver", "He delivered the answer.", False),
        ("oxygen", "Plants release dioxygen.", False),
    ],
)
def test_needle_in(needle: str, text: str, expected: bool) -> None:
    assert needle_in(needle, text) is expected


def test_math_metric_equals_exact_forms_and_refuses_towers() -> None:
    from tests.eval.test_eval import math_metric

    example = SimpleNamespace(answer="5/6")
    assert math_metric(example, SimpleNamespace(answer="1/2 + 1/3")) == 1.0
    assert math_metric(example, SimpleNamespace(answer="1")) == 0.0
    assert math_metric(example, SimpleNamespace(answer="9**9**9**9")) == 0.0


def test_math_metric_does_not_execute_model_output(tmp_path: Path) -> None:
    from tests.eval.test_eval import math_metric

    marker = tmp_path / "pwned"
    payload = f"__import__('pathlib').Path({str(marker)!r}).touch()"
    assert math_metric(SimpleNamespace(answer="1"), SimpleNamespace(answer=payload)) == 0.0
    assert not marker.exists()


@pytest.mark.parametrize("split", ["train", "holdout"])
def test_every_math_gold_answer_is_gradable(split: str) -> None:
    """A gold answer the safe parser rejects would score every response 0."""
    from tests.eval.loader import load_split
    from tests.eval.test_eval import math_metric

    for example in load_split("math", split):
        # Rewritten, so equality cannot come from the plain-text fallback.
        shifted = SimpleNamespace(answer=f"({example.answer}) + 0")
        assert math_metric(example, shifted) == 1.0, example.answer
        wrong = SimpleNamespace(answer=f"({example.answer}) + 1")
        assert math_metric(example, wrong) == 0.0, example.answer


@pytest.mark.parametrize("domain", ["math", "code", "general", "code_exec"])
def test_holdout_has_at_least_50_items(domain: str) -> None:
    from tests.eval.loader import load_split

    assert len(load_split(domain, "holdout")) >= 50


def test_general_metric_accepts_any_needle() -> None:
    example = SimpleNamespace(must_contain=["4", "four"])
    assert general_metric(example, SimpleNamespace(answer="There are four.")) == 1.0
    assert general_metric(example, SimpleNamespace(answer="There are 40.")) == 0.0
    assert general_metric(example, SimpleNamespace()) == 0.0


def _judge_lm(verdict: str) -> dspy.LM:
    return dspy.LM(
        "openai/mock-judge",
        api_key="x",
        cache=False,
        mock_response=f"[[ ## correct ## ]]\n{verdict}\n\n[[ ## completed ## ]]",
    )


@pytest.mark.parametrize(("verdict", "expected"), [("True", 1.0), ("False", 0.0)])
def test_judge_metric_follows_the_verdict(
    monkeypatch: pytest.MonkeyPatch, verdict: str, expected: float
) -> None:
    monkeypatch.setattr(judge, "get_lm", lambda role: _judge_lm(verdict))
    example = dspy.Example(question="Capital of Canada?", must_contain=["Ottawa"])
    assert judge.general_judge_metric(example, SimpleNamespace(answer="Ottawa.")) == expected


def test_judge_metric_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    example = dspy.Example(question="Capital of Canada?", must_contain=["Ottawa"])
    # No answer: never consults the judge.
    monkeypatch.setattr(judge, "get_lm", lambda role: pytest.fail("judge should not be called"))
    assert judge.general_judge_metric(example, SimpleNamespace(answer="  ")) == 0.0
    # Unparseable verdict: counted as wrong, not as right.
    monkeypatch.setattr(judge, "get_lm", lambda role: _judge_lm("perhaps"))
    assert judge.general_judge_metric(example, SimpleNamespace(answer="Ottawa.")) == 0.0


def test_judge_outage_is_an_error_not_a_score(monkeypatch: pytest.MonkeyPatch) -> None:
    """A judge that cannot be reached must fail the run, not report 0.0."""
    down = dspy.LM(
        "openai/judge-down", api_key="x", api_base="http://127.0.0.1:9", cache=False, num_retries=0
    )
    monkeypatch.setattr(judge, "get_lm", lambda role: down)
    example = dspy.Example(question="Capital of Canada?", must_contain=["Ottawa"])
    with pytest.raises(Exception):  # noqa: B017 - any provider error must propagate
        judge.general_judge_metric(example, SimpleNamespace(answer="Ottawa."))


@pytest.mark.parametrize(
    "answer",
    [
        "299,792,458 m/s",
        "It is 299792458 metres per second.",
        "about 3 x 10^8 m/s",
        "≈ 2.998 × 10^8 m/s",  # noqa: RUF001 - what models actually write
    ],
)
def test_speed_of_light_gold_accepts_real_answers(answer: str) -> None:
    from tests.eval.loader import load_split

    row = next(e for e in load_split("general", "train") if "speed of light" in e.question)
    assert general_metric(row, SimpleNamespace(answer=answer)) == 1.0
