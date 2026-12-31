import json
import logging
import os

from data.loader import load_rar_dataset
from data.preprocess import preprocess_dataset
from policy.generator import PolicyGenerator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpx2").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


def main():
    dataset_name = "anisha2102/RaR-Medicine-20k-o3-mini"
    revision = "main"
    num_samples = 10
    seed = 42

    dataset = load_rar_dataset(
        dataset_name,
        split="train",
        revision=revision,
        num_samples=num_samples,
        seed=seed,
    )

    dataset = preprocess_dataset(dataset)

    policy = PolicyGenerator(
        model_name=os.getenv("POLICY_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
    )

    sample = dataset[0]

    responses = policy.generate_policy(
        prompt=sample["prompt"],
        num_responses=4,
        max_new_tokens=512,
        temperature=0.7,
        top_p=0.95,
    )

    result = {
        "id": sample["id"],
        "prompt": sample["prompt"],
        "reference_answer": sample["reference_answer"],
        "rubric": sample["rubric"],
        "responses": responses,
    }

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
