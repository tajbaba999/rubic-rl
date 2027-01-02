"""Compare the five reward methods with python -m scripts.run_reward_comparison."""

import logging
import os

import pandas as pd
from dotenv import load_dotenv
from openai import AuthenticationError

from data.loader import load_rar_dataset
from data.preprocess import preprocess_dataset
from evaluation.reward_comparison import RewardComparison
from judges.client import JudgeClient
from policy.generator import PolicyGenerator


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    for name in ("httpx", "httpx2", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)

    load_dotenv()
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if key.lower() in {
        "",
        "your_api_key",
        "your_api_key_here",
        "your_actual_api_key_here",
    }:
        raise SystemExit(
            "Set OPENAI_API_KEY in .env or your shell before comparing rewards."
        )

    seed = 42
    dataset = load_rar_dataset(
        dataset_name="ScaleAI/RaR-Science",
        split="val",
        num_samples=5,
        seed=seed,
    )
    dataset = preprocess_dataset(dataset)

    judge = JudgeClient()
    model_name = os.getenv("POLICY_MODEL")
    policy = PolicyGenerator(model_name=model_name) if model_name else PolicyGenerator()
    comparison = RewardComparison(policy=policy, judge=judge)
    results = comparison.run(dataset=dataset, num_responses=4, seed=seed)
    summary = comparison.summarize(results)
    comparison.save_results(results=results, summary=summary)

    print("\nMean Rewards:")
    print(pd.Series(summary["mean_rewards"]).round(4).to_string())
    print("\nRewards by Response Type:")
    print(
        pd.DataFrame.from_dict(summary["rewards_by_type"], orient="index")
        .round(4)
        .to_string()
    )
    print("\nRank Correlation:")
    print(
        pd.DataFrame(summary["rank_correlation"], dtype=float)
        .round(4)
        .to_string(na_rep="N/A")
    )


if __name__ == "__main__":
    try:
        main()
    except AuthenticationError:
        raise SystemExit(
            "OpenAI rejected the judge credentials. Check OPENAI_API_KEY."
        ) from None
