import os

from dotenv import load_dotenv
from openai import AuthenticationError
from pydantic import BaseModel, Field

from judges.client import JudgeClient


class Evaluation(BaseModel):
    score: int = Field(ge=1, le=5)
    reasoning: str


def main():
    load_dotenv()
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if key.lower() in {"", "your_api_key", "your_api_key_here"}:
        raise SystemExit(
            "Set OPENAI_API_KEY in the project's .env file or shell before running the judge."
        )

    judge = JudgeClient()

    result = judge.evaluate(
        system_prompt=(
            "You are an impartial evaluator. "
            "Evaluate the answer for factual correctness "
            "and completeness. "
            "Assign a score between 1 and 5."
        ),
        user_prompt=(
            "Question: What is reinforcement learning?\n\n"
            "Answer: Reinforcement learning is a method "
            "where an agent learns through interaction "
            "with an environment and receives rewards."
        ),
        response_format=Evaluation,
    )

    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    try:
        main()
    except AuthenticationError:
        raise SystemExit(
            "OpenAI rejected the judge credentials (401). Check OPENAI_API_KEY "
            "in your shell and .env file."
        ) from None
