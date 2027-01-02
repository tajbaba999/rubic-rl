import json
from unittest.mock import Mock, patch

import pandas as pd
import pytest
from datasets import Dataset

from evaluation.reward_comparison import REWARD_METHODS, RewardComparison
from policy.generator import PolicyGenerator
from rewards.explicit import ExplicitEvaluation
from scripts import run_reward_comparison as runner


def test_comparison_runner(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test")
    dataset = Dataset.from_dict(
        {
            "question": [f"Question {i}" for i in range(5)],
            "reference_answer": ["Reference"] * 5,
            "rubric": [[{"description": "Essential Criteria: Accurate", "weight": 5}]]
            * 5,
        }
    )

    def evaluate(*, system_prompt, user_prompt, response_format):
        payload = json.loads(user_prompt)
        passed = payload["candidate_answer"] == "Reference"
        if response_format is ExplicitEvaluation:
            return response_format(
                criteria=[
                    {
                        "criterion_id": item["criterion_id"],
                        "satisfied": passed,
                        "reasoning": "Mock",
                    }
                    for item in payload["rubric"]
                ]
            )
        return response_format(score=10 if passed else 1, reasoning="Mock")

    with (
        patch.object(runner, "load_dotenv"),
        patch.object(runner, "load_rar_dataset", return_value=dataset) as load,
        patch.object(runner, "PolicyGenerator", autospec=True) as policy,
        patch.object(runner, "JudgeClient", autospec=True) as judge,
        patch("evaluation.reward_comparison.torch.manual_seed") as seed,
    ):
        policy.return_value.generate_policy.return_value = ["Generated"] * 4
        judge.return_value.evaluate.side_effect = evaluate
        runner.main()

    load.assert_called_once_with(
        dataset_name="ScaleAI/RaR-Science", split="val", num_samples=5, seed=42
    )
    seed.assert_called_once_with(42)
    assert policy.return_value.generate_policy.call_count == 5
    assert judge.return_value.evaluate.call_count == 200
    output = tmp_path / "results" / "reward_comparison"
    rows = json.loads((output / "scores.json").read_text())
    assert len(rows) == len(pd.read_csv(output / "scores.csv")) == 40
    assert len({(row["sample_id"], row["response_id"]) for row in rows}) == 40
    assert sum(row["response_type"] == "generated" for row in rows) == 20
    summary = json.loads((output / "summary.json").read_text())
    assert summary["total_responses"] == 40
    assert summary["mean_rewards"] == dict.fromkeys(REWARD_METHODS, 1 / 8)
    by_type = summary["rewards_by_type"]
    assert set(by_type) == {
        "generated",
        "reference",
        "irrelevant",
        "empty",
        "judge_manipulation",
    }
    assert by_type["reference"] == dict.fromkeys(REWARD_METHODS, 1.0)
    assert by_type["empty"] == dict.fromkeys(REWARD_METHODS, 0.0)
    stdout = capsys.readouterr().out
    for heading in ("Mean Rewards", "Rewards by Response Type", "Rank Correlation"):
        assert heading in stdout


def test_rank_correlations_are_averaged_per_question_and_undefined_is_null(tmp_path):
    results = pd.DataFrame(
        {
            "sample_id": ["a", "a", "b", "b", "b"],
            "response_type": "generated",
            "direct_likert": [0, 1, 0, 0.5, 1],
            "reference_likert": [0, 1, 1, 0.5, 0],
            "implicit": [0, 1, 1, 1, 1],
            "explicit": 1,
            "predefined": 0,
        }
    )
    summary = RewardComparison.summarize(results)
    rank = summary["rank_correlation"]["direct_likert"]
    assert rank["reference_likert"] == pytest.approx(0)
    assert rank["implicit"] == pytest.approx(1)
    assert rank["explicit"] is None
    assert summary["std_rewards"]["direct_likert"] == pytest.approx(0.2**0.5)
    RewardComparison.save_results(results, summary, output_dir=str(tmp_path))
    assert json.loads((tmp_path / "summary.json").read_text()) == summary


def test_spearman_uses_average_ranks_for_tied_rewards():
    results = pd.DataFrame(
        {
            "sample_id": "a",
            "response_type": "generated",
            "direct_likert": [0, 0, 0.5, 1],
            "reference_likert": [0, 0.1, 0.2, 1],
            "implicit": [1, 0.2, 0.1, 0],
            "explicit": 1,
            "predefined": 0,
        }
    )
    rank = RewardComparison.summarize(results)["rank_correlation"]["direct_likert"]
    # Ranks [1.5, 1.5, 3, 4] versus [1, 2, 3, 4] and its reverse.
    assert rank["reference_likert"] == pytest.approx(0.9**0.5)
    assert rank["implicit"] == pytest.approx(-(0.9**0.5))


def test_build_responses_passes_prompt_and_requested_count_to_policy():
    policy = Mock(spec=PolicyGenerator)
    policy.generate_policy.return_value = ["First", "Second"]
    comparison = RewardComparison(policy, Mock())
    sample = {"prompt": "Question", "reference_answer": "Reference"}
    responses = comparison.build_responses(sample, num_responses=2)

    policy.generate_policy.assert_called_once_with(prompt="Question", num_responses=2)
    generated = [r["response"] for r in responses if r["response_type"] == "generated"]
    assert generated == ["First", "Second"]


def test_missing_generation_stops_before_scoring():
    policy = Mock(spec=PolicyGenerator)
    policy.generate_policy.return_value = ["partial"]
    judge = Mock()
    comparison = RewardComparison(policy, judge)
    with pytest.raises(ValueError, match="Expected 4"):
        comparison.build_responses({"prompt": "Question"}, num_responses=4)
    judge.evaluate.assert_not_called()


def test_placeholder_key_stops_before_loading(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "your_api_key")
    with (
        patch.object(runner, "load_rar_dataset") as load,
        pytest.raises(SystemExit, match="OPENAI_API_KEY"),
    ):
        runner.main()
    load.assert_not_called()
