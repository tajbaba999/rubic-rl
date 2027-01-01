import json
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from rewards import (
    ExplicitReward,
    ImplicitReward,
    LikertReward,
    PredefinedReward,
    ReferenceLikertReward,
)
from rewards.explicit import ExplicitEvaluation
from rewards.implicit import ImplicitEvaluation
from rewards.likert import LikertEvaluation
from rewards.reference_likert import ReferenceLikertEvaluation


@pytest.mark.parametrize(
    ("evaluator", "schema"),
    [(LikertReward, LikertEvaluation), (ImplicitReward, ImplicitEvaluation)],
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


def test_reference_likert_reward():
    judge = Mock()
    judge.evaluate.return_value = ReferenceLikertEvaluation(score=10, reasoning="Match")
    assert ReferenceLikertReward(judge).evaluate("Q", "A", "A") == 1.0


def test_predefined_reward():
    def evaluate(*, user_prompt, response_format, **kwargs):
        criteria = json.loads(user_prompt)["criteria"]
        assert criteria
        return response_format(
            criteria=[
                {
                    "criterion_id": item["criterion_id"],
                    "satisfied": True,
                    "reasoning": True,
                }
                for item in criteria
            ]
        )

    judge = Mock()
    judge.evaluate.side_effect = evaluate
    assert PredefinedReward(judge).evaluate("Q", "A") == pytest.approx(1.0)


@pytest.mark.parametrize("ids", [[], ["a", "a"], ["a", "unknown"]])
def test_explicit_reward_requires_each_criterion_once(ids):
    rubric = [
        {"id": key, "description": key, "weight": "essential"} for key in ("a", "b")
    ]
    judge = Mock()
    judge.evaluate.return_value = ExplicitEvaluation(
        criteria=[
            {"criterion_id": key, "satisfied": True, "reasoning": True} for key in ids
        ]
    )
    with pytest.raises(ValueError, match="exactly once"):
        ExplicitReward(judge).evaluate("Q", "A", rubric)
