import logging

from data.loader import load_rar_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


def main():
    dataset_name = "anisha2102/RaR-Medicine-20k-o3-mini"
    revision = "main"
    num_samples = 10
    seed = 42

    try:
        dataset = load_rar_dataset(
            dataset_name,
            split="train",
            revision=revision,
            num_samples=num_samples,
            seed=seed,
        )
        logging.info(
            f"Successfully loaded dataset '{dataset_name}' with {len(dataset)} samples."
        )
    except Exception as e:
        logging.error(f"Failed to load dataset '{dataset_name}': {e}")


if __name__ == "__main__":
    main()
