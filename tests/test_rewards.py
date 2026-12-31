from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from rewards.implicit import ImplicitEvaluation, ImplicitEvaluator
from rewards.likert import LikertEvaluation, LikertEvaluator


@pytest.mark.parametrize(
    ("evaluator", "schema"),
    [(LikertEvaluator, LikertEvaluation), (ImplicitEvaluator, ImplicitEvaluation)],
)
@pytest.mark.parametrize(("score", "expected"), [(1, 0.0), (4, 1 / 3), (10, 1.0)])
def test_normalized_reward(evaluator, schema, score, expected):
    judge = Mock()
    judge.evaluate.return_value = schema(score=score, reasoning="Test rating")
    assert evaluator(judge).evaluate("Question", "Answer") == pytest.approx(expected)
    assert judge.evaluate.call_args.kwargs["response_format"] is schema


@pytest.mark.parametrize("schema", [LikertEvaluation, ImplicitEvaluation])
@pytest.mark.parametrize("score", [0, 11])
def test_invalid_score(schema, score):
    with pytest.raises(ValidationError):
        schema(score=score, reasoning="Outside the scale")
