from __future__ import annotations

import os
import pickle
from dataclasses import dataclass, asdict
from typing import Any, Dict

import mlflow
import numpy as np
from sklearn.metrics import precision_recall_curve, precision_score, recall_score, roc_auc_score
from tensorflow import keras
from tensorflow.keras import layers

from src.exception import wrap_exception
from src.logger import get_logger


logger = get_logger("autoencoder_training")


@dataclass
class AutoencoderTrainerConfig:
    artifacts_dir: str = os.path.join(os.path.dirname(os.path.dirname(__file__)), "..", "artifacts")
    model_filename: str = "autoencoder_model.pkl"
    scaler_filename: str = "autoencoder_scaler.pkl"
    mlflow_experiment: str = "fraud-detection-autoencoder"
    epochs: int = 10
    batch_size: int = 2048
    validation_split: float = 0.2


class AutoencoderTrainer:
    def __init__(self, config: AutoencoderTrainerConfig | None = None) -> None:
        self.config = config or AutoencoderTrainerConfig()

    def _build_model(self, input_dim: int) -> keras.Model:
        inputs = keras.Input(shape=(input_dim,))
        x = layers.Dense(16, activation="relu")(inputs)
        x = layers.Dense(8, activation="relu")(x)
        x = layers.Dense(16, activation="relu")(x)
        outputs = layers.Dense(input_dim, activation="linear")(x)
        model = keras.Model(inputs, outputs)
        model.compile(optimizer="adam", loss="mse")
        return model

    def _find_reconstruction_threshold(self, X_val: np.ndarray, model: keras.Model) -> float:
        recon = model.predict(X_val)
        errors = np.mean(np.square(X_val - recon), axis=1)
        threshold = float(np.percentile(errors, 95))
        logger.info(f"Selected reconstruction error threshold={threshold:.6f}")
        return threshold

    def _evaluate(
        self, X_test: np.ndarray, y_test: np.ndarray, model: keras.Model, threshold: float
    ) -> Dict[str, float]:
        recon = model.predict(X_test)
        errors = np.mean(np.square(X_test - recon), axis=1)
        scores = (errors - errors.min()) / (errors.max() - errors.min() + 1e-8)

        roc_auc = roc_auc_score(y_test, scores)
        y_pred = (errors >= threshold).astype(int)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = 2 * (precision * recall) / (precision + recall + 1e-8)

        logger.info(
            f"[Autoencoder] ROC-AUC={roc_auc:.4f}, precision={precision:.4f}, recall={recall:.4f}, f1={f1:.4f}"
        )
        return {"roc_auc": roc_auc, "precision": precision, "recall": recall, "f1": f1}

    def train(
        self,
        X_train_normal: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        scaler: Any,
    ) -> Dict[str, Any]:
        """
        Train autoencoder on normal transactions and evaluate as anomaly detector.
        """
        try:
            os.makedirs(self.config.artifacts_dir, exist_ok=True)
            mlflow.set_experiment(self.config.mlflow_experiment)

            with mlflow.start_run(run_name="autoencoder_model") as run:
                input_dim = X_train_normal.shape[1]
                model = self._build_model(input_dim)

                mlflow.log_params(
                    {
                        "input_dim": input_dim,
                        "epochs": self.config.epochs,
                        "batch_size": self.config.batch_size,
                        "validation_split": self.config.validation_split,
                    }
                )

                history = model.fit(
                    X_train_normal,
                    X_train_normal,
                    epochs=self.config.epochs,
                    batch_size=self.config.batch_size,
                    validation_split=self.config.validation_split,
                    verbose=1,
                )

                threshold = self._find_reconstruction_threshold(X_train_normal, model)
                metrics = self._evaluate(X_test, y_test, model, threshold)

                for k, v in metrics.items():
                    mlflow.log_metric(k, float(v))
                mlflow.log_metric("reconstruction_threshold", threshold)

                model_path = os.path.join(self.config.artifacts_dir, self.config.model_filename)
                scaler_path = os.path.join(self.config.artifacts_dir, self.config.scaler_filename)

                with open(model_path, "wb") as f:
                    pickle.dump(model, f)
                with open(scaler_path, "wb") as f:
                    pickle.dump(scaler, f)

                logger.info(f"Saved autoencoder model to {model_path}")
                logger.info(f"Saved autoencoder scaler to {scaler_path}")

                mlflow.log_artifact(model_path, artifact_path="models")
                mlflow.log_artifact(scaler_path, artifact_path="preprocessing")

                return {
                    "run_id": run.info.run_id,
                    "metrics": metrics,
                    "threshold": threshold,
                    "config": asdict(self.config),
                }
        except Exception as e:  # noqa: BLE001
            logger.exception("Error during autoencoder training")
            raise wrap_exception("Error during autoencoder training", e) from e

