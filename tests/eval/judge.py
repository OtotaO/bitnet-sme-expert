"""LLM-as-judge metric for the ``general`` domain.

The needle metric in ``test_eval.py`` is cheap and deterministic but shallow: it
passes an answer that merely *mentions* the right term ("it is not Ottawa") and
fails a correct answer phrased without it. This grades meaning instead.

Opt-in (``run_eval.py --general-metric judge``) because it doubles the LM calls
and adds judge variance — the judge is itself a model, so a judged score is an
estimate on top of an estimate. It runs under the ``judge`` LM role
(``DSPY_LM_JUDGE``, pinned to temperature 0 by the eval runner); use a model at
least as strong as the one being graded.

Honest scope: the committed general set is closed-book trivia, which today's
models answer near-perfectly under *any* grader. The judge fixes the grader's
false positives/negatives; it does not add headroom the questions don't have.
"""

from __future__ import annotations

import dspy
from dspy.utils.exceptions import AdapterParseError
from pydantic import ValidationError

from app.llm import get_lm

# How DSPy reports output that does not fit the signature: no such fields, or a value
# of the wrong type (``confidence: high``). Both are the model's failure, not an outage.
UNPARSEABLE = (AdapterParseError, ValidationError)


class JudgeAnswer(dspy.Signature):
    """Grade a candidate answer to a factual question against the accepted answers.

    The candidate is correct only if it clearly asserts a fact equivalent to one
    of the accepted answers. Mark it incorrect if it asserts something else,
    hedges between several answers, contradicts an accepted answer, or does not
    answer. Ignore style, length, and extra correct detail.
    """

    question: str = dspy.InputField()
    accepted_answers: list[str] = dspy.InputField(
        desc="Any one of these (or an equivalent phrasing) is correct"
    )
    candidate_answer: str = dspy.InputField()
    correct: bool = dspy.OutputField(desc="True iff the candidate is correct")


_judge = dspy.Predict(JudgeAnswer)


def general_judge_metric(example: dspy.Example, prediction: dspy.Prediction, *_, **__) -> float:
    """1.0 if the judge LM rules the answer correct, else 0.0.

    An unparseable verdict scores 0.0; a judge that cannot be reached raises.
    """
    answer = str(getattr(prediction, "answer", "") or "").strip()
    if not answer:
        return 0.0
    lm = get_lm("judge")
    try:
        with dspy.context(lm=lm):
            verdict = _judge(
                question=example.question,
                accepted_answers=list(example.must_contain),
                candidate_answer=answer,
            )
    except UNPARSEABLE:
        # An unparseable verdict is not evidence the answer was right. Anything
        # else (auth, rate limit, outage) propagates: a broken judge must fail
        # the run as an error, not report a believable score of 0.
        return 0.0
    return float(verdict.correct is True)
