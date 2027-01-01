from pydantic import BaseModel, Field


class LikertEvaluation(BaseModel):
    score: int = Field(ge=1, le=10)
    reasoning: str


def normalize_score(score: int) -> float:
    if not 1 <= score <= 10:
        raise ValueError("Score must be between 1 and 10")
    return (score - 1) / 9
