from __future__ import annotations

import os
import pickle
from dataclasses import dataclass, asdict
from typing import Any, Dict, Tuple

import mlflow
import numpy as np
from sklearn.metrics import (
    auc,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from tensorflow import keras
from tensorflow.keras import layers

from src.exception import wrap_exception
from src.logger import get_logger


logger = get_logger("model_training")


@dataclass
class ModelTrainerConfig:
    artifacts_dir: str = os.path.join(os.path.dirname(os.path.dirname(__file__)), "..", "artifacts")
    model_filename: str = "dnn_model.pkl"
    scaler_filename: str = "scaler.pkl"
    mlflow_experiment: str = "fraud-detection-dnn"
    epochs: int = 20
    batch_size: int = 4096
    validation_split: float = 0.2


class ModelTrainer:
    def __init__(self, config: ModelTrainerConfig | None = None) -> None:
        self.config = config or ModelTrainerConfig()

    def _build_model(self, input_dim: int) -> keras.Model:
        model = keras.Sequential(
            [
                layers.Input(shape=(input_dim,)),
                layers.Dense(64, activation="relu"),
                layers.Dropout(0.3),
                layers.Dense(32, activation="relu"),
                layers.Dropout(0.3),
                layers.Dense(1, activation="sigmoid"),
            ]
        )
        model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
        return model

    def _compute_class_weights(self, y_train: np.ndarray) -> Dict[int, float]:
        from sklearn.utils.class_weight import compute_class_weight

        classes = np.unique(y_train)
        weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
        return {int(c): float(w) for c, w in zip(classes, weights, strict=True)}

    def _evaluate(
        self, y_true: np.ndarray, y_pred_proba: np.ndarray, threshold: float = 0.5
    ) -> Tuple[Dict[str, float], np.ndarray]:
        y_pred = (y_pred_proba >= threshold).astype(int)
        roc_auc = roc_auc_score(y_true, y_pred_proba)

        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
        cm = confusion_matrix(y_true, y_pred)

        logger.info(f"ROC-AUC={roc_auc:.4f}, precision={precision:.4f}, recall={recall:.4f}, f1={f1:.4f}")
        return {"roc_auc": roc_auc, "precision": precision, "recall": recall, "f1": f1}, cm

    def _find_best_threshold(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
        precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
        f1_scores = 2 * precision * recall / (precision + recall + 1e-8)
        best_idx = int(np.argmax(f1_scores))
        if best_idx == len(thresholds):
            best_idx = len(thresholds) - 1
        best_threshold = float(thresholds[best_idx])
        logger.info(f"Selected best threshold={best_threshold:.4f} based on F1")
        return best_threshold

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        scaler: Any,
    ) -> Dict[str, Any]:
        """
        Train the deep neural network, log metrics to MLflow, and persist artifacts via pickle.
        """
        try:
            os.makedirs(self.config.artifacts_dir, exist_ok=True)
            mlflow.set_experiment(self.config.mlflow_experiment)

            with mlflow.start_run(run_name="dnn_model") as run:
                input_dim = X_train.shape[1]
                model = self._build_model(input_dim)

                class_weights = self._compute_class_weights(y_train)
                logger.info(f"Using class weights: {class_weights}")

                mlflow.log_params(
                    {
                        "input_dim": input_dim,
                        "epochs": self.config.epochs,
                        "batch_size": self.config.batch_size,
                        "validation_split": self.config.validation_split,
                        "class_weights": class_weights,
                    }
                )

                history = model.fit(
                    X_train,
                    y_train,
                    epochs=self.config.epochs,
                    batch_size=self.config.batch_size,
                    validation_split=self.config.validation_split,
                    class_weight=class_weights,
                    verbose=1,
                )

                y_test_proba = model.predict(X_test).ravel()
                best_threshold = self._find_best_threshold(y_test, y_test_proba)
                metrics, cm = self._evaluate(y_test, y_test_proba, threshold=best_threshold)

                for k, v in metrics.items():
                    mlflow.log_metric(k, float(v))
                mlflow.log_metric("best_threshold", best_threshold)

                # Optional ROC curve logging
                fpr, tpr, _ = roc_curve(y_test, y_test_proba)
                pr, rc, _ = precision_recall_curve(y_test, y_test_proba)
                mlflow.log_metric("roc_auc_curve", float(auc(fpr, tpr)))
                mlflow.log_metric("pr_auc_curve", float(auc(rc, pr)))

                model_path = os.path.join(self.config.artifacts_dir, self.config.model_filename)
                scaler_path = os.path.join(self.config.artifacts_dir, self.config.scaler_filename)

                with open(model_path, "wb") as f:
                    pickle.dump(model, f)
                with open(scaler_path, "wb") as f:
                    pickle.dump(scaler, f)

                logger.info(f"Saved trained DNN model to {model_path}")
                logger.info(f"Saved scaler to {scaler_path}")

                mlflow.log_artifact(model_path, artifact_path="models")
                mlflow.log_artifact(scaler_path, artifact_path="preprocessing")

                return {
                    "run_id": run.info.run_id,
                    "metrics": metrics,
                    "confusion_matrix": cm.tolist(),
                    "best_threshold": best_threshold,
                    "config": asdict(self.config),
                }
        except Exception as e:  # noqa: BLE001
            logger.exception("Error during model training")
            raise wrap_exception("Error during model training", e) from e

