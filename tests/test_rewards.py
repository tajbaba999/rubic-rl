"""Offline reward calculations and judge request contracts for all five methods."""

import json
from itertools import product
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from judges.client import JudgeClient
from rewards import (
    ExplicitReward,
    ImplicitReward,
    LikertReward,
    PredefinedReward,
    ReferenceLikertReward,
)
from rewards.common import LikertEvaluation, normalize_score
from rewards.explicit import CriterionEvaluation, ExplicitEvaluation
from rewards.implicit import ImplicitEvaluation
from rewards.predefined import PREDEFINED_RUBRIC
from rewards.reference_likert import ReferenceLikertEvaluation

QUESTION = "What is reinforcement learning?"
RESPONSE = "An agent interacts with an environment to maximize cumulative rewards."
REFERENCE = "The agent learns a policy from actions, states and rewards."
RUBRIC = [
    {
        "title": "Interaction",
        "description": "Explains agent interaction.",
        "weight": "essential",
    },
    {
        "title": "Objective",
        "description": "Explains cumulative rewards.",
        "weight": "important",
    },
    {"title": "Example", "description": "Gives an example.", "weight": "optional"},
    {"title": "Errors", "description": "Makes a false claim.", "weight": "pitfall"},
]


@pytest.fixture
def judge():
    return Mock(spec=JudgeClient)


def request_payload(judge, schema):
    judge.evaluate.assert_called_once()
    kwargs = judge.evaluate.call_args.kwargs
    assert kwargs["response_format"] is schema
    payload = json.loads(kwargs["user_prompt"])
    assert payload.pop("question") == QUESTION
    assert payload.pop("candidate_answer") == RESPONSE
    return payload


def explicit_result(decisions, ids=None):
    if ids is None:
        ids = range(len(decisions))
    return ExplicitEvaluation(
        criteria=[
            CriterionEvaluation(
                criterion_id=key, satisfied=passed, reasoning="Mock decision"
            )
            for key, passed in zip(ids, decisions, strict=True)
        ]
    )


@pytest.mark.parametrize("score", range(1, 11))
def test_normalize_score(score):
    assert normalize_score(score) == pytest.approx((score - 1) / 9)


@pytest.mark.parametrize("score", [-1, 0, 11, 100, True, 5.5])
def test_invalid_score(score):
    with pytest.raises(ValueError):
        normalize_score(score)


@pytest.mark.parametrize(
    "schema", [LikertEvaluation, ReferenceLikertEvaluation, ImplicitEvaluation]
)
@pytest.mark.parametrize("score", [0, 5.5, 11, True, "8"])
def test_reject_invalid_judge_rating(schema, score):
    with pytest.raises(ValidationError):
        schema(score=score, reasoning="Invalid rating")


@pytest.mark.parametrize(
    "reward_class,schema,extra",
    [
        (LikertReward, LikertEvaluation, {}),
        (
            ReferenceLikertReward,
            ReferenceLikertEvaluation,
            {"reference_answer": REFERENCE},
        ),
        (ImplicitReward, ImplicitEvaluation, {"rubric": RUBRIC}),
    ],
    ids=["direct", "reference", "implicit"],
)
@pytest.mark.parametrize("score,expected", [(1, 0.0), (8, 7 / 9), (10, 1.0)])
def test_rating_and_input_isolation(
    judge, reward_class, schema, extra, score, expected
):
    judge.evaluate.return_value = schema(score=score, reasoning="Mock rating")
    reward = reward_class(judge).evaluate(QUESTION, RESPONSE, **extra)
    assert reward == pytest.approx(expected)
    assert request_payload(judge, schema) == extra


def test_implicit_without_supplied_rubric(judge):
    judge.evaluate.return_value = ImplicitEvaluation(score=9, reasoning="Strong answer")
    assert ImplicitReward(judge).evaluate(QUESTION, RESPONSE) == pytest.approx(8 / 9)
    assert request_payload(judge, ImplicitEvaluation) == {}


@pytest.mark.parametrize("reference", ["", " \n "])
def test_empty_reference(judge, reference):
    with pytest.raises(ValueError):
        ReferenceLikertReward(judge).evaluate(QUESTION, RESPONSE, reference)
    judge.evaluate.assert_not_called()


@pytest.mark.parametrize("reward_class", [ExplicitReward, ImplicitReward])
def test_empty_rubric(judge, reward_class):
    with pytest.raises(ValueError):
        reward_class(judge).evaluate(QUESTION, RESPONSE, [])
    judge.evaluate.assert_not_called()


@pytest.mark.parametrize(
    "decisions",
    list(product([False, True], repeat=4)),
    ids=lambda decisions: "".join("Y" if passed else "N" for passed in decisions),
)
def test_explicit_weighted_reward(judge, decisions):
    # Independent integer weights. A satisfied pitfall means the mistake was avoided.
    essential, important, optional, avoided_pitfall = decisions
    expected = (
        10 * essential + 7 * important + 3 * optional + 9 * avoided_pitfall
    ) / 29
    judge.evaluate.return_value = explicit_result(decisions)
    actual = ExplicitReward(judge).evaluate(QUESTION, RESPONSE, RUBRIC)
    assert actual == pytest.approx(expected)
    assert 0 <= actual <= 1


def test_explicit_matches_custom_ids_even_if_judge_reorders_results(judge):
    rubric = [dict(RUBRIC[0], id="core"), dict(RUBRIC[2], id="example")]
    judge.evaluate.return_value = explicit_result([True, False], ["example", "core"])
    reward = ExplicitReward(judge).evaluate(QUESTION, RESPONSE, rubric)
    assert reward == pytest.approx(0.3 / 1.3)
    criteria = request_payload(judge, ExplicitEvaluation)["rubric"]
    assert [item["criterion_id"] for item in criteria] == ["core", "example"]


def test_explicit_rar_numeric_weights_use_named_categories(judge):
    # RaR stores numeric weights and puts the category in the description.
    rubric = [
        {"weight": 4, "description": "Essential Criteria: Explains interaction."},
        {"weight": 4, "description": "Important Criteria: States the objective."},
        {"weight": 2, "description": "Optioanl Criteria: Provides an example."},
        {"weight": -1, "description": "Pitfall Criteria: Makes false claims."},
    ]
    judge.evaluate.return_value = explicit_result([True, False, False, True])
    assert ExplicitReward(judge).evaluate(QUESTION, RESPONSE, rubric) == pytest.approx(
        1.9 / 2.9
    )
    sent = request_payload(judge, ExplicitEvaluation)["rubric"]
    assert [item["category"] for item in sent] == [
        "essential",
        "important",
        "optional",
        "pitfall",
    ]


@pytest.mark.parametrize(
    "rubric",
    [
        [dict(RUBRIC[0], weight="unknown")],
        [dict(RUBRIC[0], id="duplicate"), dict(RUBRIC[1], id="duplicate")],
        [dict(RUBRIC[0], id=" ")],
        [dict(RUBRIC[0], weight=99)],
        [dict(RUBRIC[0], weight=3)],
        [{"weight": "essential"}],
    ],
    ids=[
        "unknown_weight",
        "duplicate_id",
        "blank_id",
        "bad_number",
        "missing_label",
        "missing_description",
    ],
)
def test_explicit_invalid_rubric(judge, rubric):
    with pytest.raises(ValueError):
        ExplicitReward(judge).evaluate(QUESTION, RESPONSE, rubric)
    judge.evaluate.assert_not_called()


@pytest.mark.parametrize(
    "invalid", [{"criterion_id": True}, {"satisfied": "yes"}, {"reasoning": True}]
)
def test_explicit_rejects_malformed_judge_fields(invalid):
    fields = {"criterion_id": 0, "satisfied": True, "reasoning": "Correct"}
    with pytest.raises(ValidationError):
        CriterionEvaluation(**(fields | invalid))


@pytest.mark.parametrize(
    "ids",
    [[], [0, 1, 2], [0, 1, 2, 2], [0, 1, 2, 99], [0, 1, 2, 3, 3]],
    ids=["empty", "missing", "duplicate", "unknown", "extra_duplicate"],
)
def test_explicit_invalid_judge_output(judge, ids):
    judge.evaluate.return_value = explicit_result([True] * len(ids), ids)
    with pytest.raises(ValueError, match="exactly once"):
        ExplicitReward(judge).evaluate(QUESTION, RESPONSE, RUBRIC)
    judge.evaluate.assert_called_once()


def test_predefined_reward_uses_builtin_rubric(judge):
    judge.evaluate.return_value = explicit_result([True] * len(PREDEFINED_RUBRIC))
    assert PredefinedReward(judge).evaluate(QUESTION, RESPONSE) == pytest.approx(1.0)
    payload = request_payload(judge, ExplicitEvaluation)
    assert set(payload) == {"rubric"}
    for index, (sent, original) in enumerate(
        zip(payload["rubric"], PREDEFINED_RUBRIC, strict=True)
    ):
        assert sent["criterion_id"] == index
        assert sent["title"] == original["title"]
        assert sent["description"] == original["description"]
        assert sent["category"] == original["weight"]


def test_judge_failure_does_not_become_a_training_reward(judge):
    judge.evaluate.side_effect = RuntimeError("Judge refused")
    with pytest.raises(RuntimeError, match="Judge refused"):
        LikertReward(judge).evaluate(QUESTION, RESPONSE)
