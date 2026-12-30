import logging
from pprint import pprint
from datasets import Dataset, load_dataset

logger = logging.getLogger(__name__)


def load_rar_dataset(
    dataset_name: str,
    split: str = "train",
    revision: str = "main",
    num_samples: int | None = None,
    seed: int = 42,
) -> Dataset:
    """
    Load a dataset from the RAR repository.

    Args:
        dataset_name (str): The name of the dataset to load.
        split (str): The split of the dataset to load (default is "train").
        revision (str): The revision of the dataset to load (default is "main").
        num_samples (int | None): The number of samples to load (default is None).
        seed (int): The random seed for sampling (default is 42).

    Returns:
        Dataset: The loaded dataset.
    """

    logger.info(
        f"Loading dataset '{dataset_name}' with split '{split}' and revision '{revision}'."
    )
    dataset = load_dataset(dataset_name, split=split, revision=revision)
    if len(dataset) == 0:
        raise ValueError(f"Dataset '{dataset_name}' with split '{split}' is empty.")

    logger.info("Total samples: %d", len(dataset))
    logger.info("Columns: %s", dataset.column_names)

    if num_samples is not None:
        if num_samples <= 0:
            raise ValueError("num_samples must be a positive integer.")

        dataset = dataset.shuffle(seed=seed).select(
            range(min(num_samples, len(dataset)))
        )

    logger.info("Selected samples: %d", len(dataset))

    pprint("Sample data:")
    pprint(dataset[:5])
    return dataset
