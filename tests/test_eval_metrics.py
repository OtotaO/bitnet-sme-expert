"""Offline tests for the eval graders (no provider calls)."""

from __future__ import annotations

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
