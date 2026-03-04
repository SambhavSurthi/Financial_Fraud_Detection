from __future__ import annotations

import os
from dataclasses import dataclass

import pandas as pd

from src.exception import FraudDetectionException, wrap_exception
from src.logger import get_logger


logger = get_logger("data_ingestion")


@dataclass
class DataIngestionConfig:
    # Project root is three levels up from this file: src/components -> src -> fraud-detection-dl
    _project_root: str = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    data_path: str = os.path.join(_project_root, "data", "creditcard.csv")
    output_dir: str = os.path.join(os.path.dirname(os.path.dirname(__file__)), "..", "artifacts")
    train_file: str = "train.csv"
    test_file: str = "test.csv"
    test_size: float = 0.2
    random_state: int = 42


class DataIngestion:
    def __init__(self, config: DataIngestionConfig | None = None) -> None:
        self.config = config or DataIngestionConfig()

    def run(self) -> tuple[str, str]:
        """
        Load the raw CSV, perform a simple train/test split and persist them as artifacts.

        Returns
        -------
        (train_path, test_path)
        """
        try:
            logger.info(f"Loading data from {self.config.data_path}")
            df = pd.read_csv(self.config.data_path)
            logger.info(f"Loaded dataset with shape={df.shape}")

            from sklearn.model_selection import train_test_split

            train_df, test_df = train_test_split(
                df, test_size=self.config.test_size, random_state=self.config.random_state, stratify=df["Class"]
            )

            os.makedirs(self.config.output_dir, exist_ok=True)

            train_path = os.path.join(self.config.output_dir, self.config.train_file)
            test_path = os.path.join(self.config.output_dir, self.config.test_file)

            train_df.to_csv(train_path, index=False)
            test_df.to_csv(test_path, index=False)

            logger.info(f"Saved train set to {train_path} (shape={train_df.shape})")
            logger.info(f"Saved test set to {test_path} (shape={test_df.shape})")

            return train_path, test_path

        except Exception as e:  # noqa: BLE001
            logger.exception("Error during data ingestion")
            raise wrap_exception("Error during data ingestion", e) from e

