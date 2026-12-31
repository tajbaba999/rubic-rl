import logging
import hashlib
from venv import logger

from datasets import Dataset

REQUIRED_COLUMNS = {
    "question",
    "reference_answer",
    "rubric",
}

def preprocess_sample(sample: dict) -> dict:
    question = sample.get("question", "").strip()
    reference_answer = sample.get("reference_answer", "").strip()
    rubric = sample.get("rubric", "").strip()

    sample_id = hashlib.sha256(
        question.encode("utf-8")
    ).hexdigest()

    return {
        "id": sample_id,
        "prompt": question,
        "reference_answer": reference_answer,
        "rubric": rubric,
    }

def preprocess_dataset(dataset: Dataset) -> Dataset:
    missing_columns = REQUIRED_COLUMNS - set(dataset.column_names)
    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    logger.info(
        "Preprocessing %d samples", len(dataset)
    )

    processed_dataset = dataset.map(
        preprocess_sample,
        remove_columns=dataset.column_names,
        description="Preprocessing dataset samples",
    )

    logger.info(
        "Preprocessing completed: %d samples",
        len(processed_dataset),
    )

    return processed_dataset