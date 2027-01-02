import logging

from transformers import logger
import match
from typing import TypeVar

from judges.client import JudgeClient

from rewards import (
    ExplicitReward,
    ImplicitReward,
    LikertReward,
    PredefinedReward,
    ReferenceLikertReward,
)

logger = logging.getLogger(__name__)

REWARD_CLASSES = {
    "direct_likert": LikertReward,
    "reference_likert": ReferenceLikertReward,
    "explicit": ExplicitReward,
    "implicit": ImplicitReward,
    "predefined": PredefinedReward,
}

def extract_text(value: str | list[dict]) -> str:
    if isinstance(value, str):
        return value
    return "\n".join(
        message["content"]
        for message in value
        if message["role"] in ("user", "assistant")
    )


def create_reward_function(
        reward_method: str,
        judge: JudgeClient,
) -> Callable[..., list[float]]:

    if reward_method not in REWARD_CLASSES:
        raise ValueError(f"Unknown reward method: {reward_method}")


    evaluator = REWARD_CLASSES[reward_method](judge)

    logger.info("Initialized reward method: %s", reward_method,)

    def reward_function(
            prompts,
            completions,
            reference_answer=None,
            rubric=None,
            **kwargs
    ) -> list[float]:

        if len(prompts) != len(completions):
            raise ValueError("Prompts and completions must have the same length")

        if reward_method == "reference_likert" and reference_answer is None:
            raise ValueError("Reference answer is required for reference_likert method")

        
        