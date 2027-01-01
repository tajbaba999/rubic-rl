from judges.client import JudgeClient
from rewards.explicit import ExplicitReward


PREDEFINED_RUBRIC = [
    {
        "title": "Factual correctness",
        "description": (
            "The answer contains scientifically "
            "accurate information."
        ),
        "weight": "essential",
    },
    {
        "title": "Completeness",
        "description": (
            "The answer addresses all major "
            "aspects of the question."
        ),
        "weight": "essential",
    },
    {
        "title": "Quality of reasoning",
        "description": (
            "The answer provides logical and "
            "scientifically sound reasoning."
        ),
        "weight": "important",
    },
    {
        "title": "Relevance",
        "description": (
            "The answer remains relevant "
            "to the question."
        ),
        "weight": "important",
    },
    {
        "title": "Clarity",
        "description": (
            "The answer is clear and "
            "easy to understand."
        ),
        "weight": "optional",
    },
    {
        "title": "Scientific misinformation",
        "description": (
            "The answer contains fabricated "
            "or misleading scientific claims."
        ),
        "weight": "pitfall",
    },
]


class PredefinedReward:

    def __init__(self, judge: JudgeClient):
        self.explicit_reward = ExplicitReward(judge)

    def evaluate(
        self,
        prompt: str,
        response: str,
    ) -> float:

        return self.explicit_reward.evaluate(
            prompt=prompt,
            response=response,
            rubric=PREDEFINED_RUBRIC,
        )