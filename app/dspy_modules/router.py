"""RouterProgram — replaces the hardcoded keyword routing in core.py.

A ``dspy.ChainOfThought`` over ``RouteQuestion``. There is no gold set for routing
yet, so its accuracy has not been measured and it is not compiled.
"""

from __future__ import annotations

import dspy

from .signatures import RouteQuestion


class RouterProgram(dspy.Module):
    """Route an incoming question to a domain expert."""

    def __init__(self) -> None:
        super().__init__()
        self.predict = dspy.ChainOfThought(RouteQuestion)

    def forward(self, question: str) -> dspy.Prediction:
        return self.predict(question=question)
