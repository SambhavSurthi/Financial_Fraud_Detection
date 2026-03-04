from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.components.autoencoder_trainer import AutoencoderTrainer, AutoencoderTrainerConfig
from src.components.data_ingestion import DataIngestion, DataIngestionConfig
from src.components.data_transformation import DataTransformation, DataTransformationConfig
from src.components.model_trainer import ModelTrainer, ModelTrainerConfig
from src.exception import wrap_exception
from src.logger import get_logger


logger = get_logger("training_pipeline")


@dataclass
class TrainingPipelineConfig:
    use_smote: bool = False


class TrainingPipeline:
    """
    Orchestrates full training for both the DNN and autoencoder models.
    """

    def __init__(
        self,
        pipeline_config: TrainingPipelineConfig | None = None,
        ingestion_config: DataIngestionConfig | None = None,
        transform_config: DataTransformationConfig | None = None,
        dnn_config: ModelTrainerConfig | None = None,
        ae_config: AutoencoderTrainerConfig | None = None,
    ) -> None:
        self.pipeline_config = pipeline_config or TrainingPipelineConfig()
        self.ingestion = DataIngestion(ingestion_config)
        if transform_config is None:
            transform_config = DataTransformationConfig(use_smote=self.pipeline_config.use_smote)
        self.transformer = DataTransformation(transform_config)
        self.dnn_trainer = ModelTrainer(dnn_config)
        self.ae_trainer = AutoencoderTrainer(ae_config)

    def run(self) -> dict:
        try:
            logger.info("Starting training pipeline")
            train_path, test_path = self.ingestion.run()

            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            X_train, y_train, scaler = self.transformer.fit_transform(train_df, target_col="Class")
            X_test, y_test = self.transformer.transform(test_df, target_col="Class")

            dnn_result = self.dnn_trainer.train(X_train, y_train, X_test, y_test, scaler)

            normal_mask = y_train == 0
            X_train_normal = X_train[normal_mask]
            ae_result = self.ae_trainer.train(X_train_normal, X_test, y_test, scaler)

            logger.info(
                f"Training completed. DNN metrics={dnn_result['metrics']}, "
                f"Autoencoder metrics={ae_result['metrics']}"
            )

            return {"dnn": dnn_result, "autoencoder": ae_result}
        except Exception as e:  # noqa: BLE001
            logger.exception("Error in training pipeline")
            raise wrap_exception("Error in training pipeline", e) from e

