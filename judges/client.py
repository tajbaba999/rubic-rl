import logging
import os
from typing import TypeVar

from openai import OpenAI
from pydantic import BaseModel

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class JudgeClient:
    def __init__(
        self, model_name: str | None = None, timeout: float = 60.0, max_retries: int = 3
    ):
        self.model_name = model_name or os.getenv("JUDGE_MODEL", "gpt-4o-mini")
        self.client = OpenAI(timeout=timeout, max_retries=max_retries)

        logger.info("Initialized JudgeClient with model: %s", self.model_name)

    def evaluate(
        self, system_prompt: str, user_prompt: str, response_format: type[T]
    ) -> T:
        response = self.client.chat.completions.parse(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            response_format=response_format,
        )

        message = response.choices[0].message

        if message.refusal:
            raise RuntimeError(f"Judge refused to evaluate: {message.refusal}")

        if message.parsed is None:
            raise RuntimeError("Judge response could not be parsed")

        if response.usage:
            logger.info(
                "Judge API usage: prompt_tokens=%d, completion_tokens=%d, total_tokens=%d",
                response.usage.prompt_tokens,
                response.usage.completion_tokens,
                response.usage.total_tokens,
            )
        return message.parsed
