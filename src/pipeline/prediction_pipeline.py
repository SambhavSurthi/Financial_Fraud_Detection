from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.exception import wrap_exception
from src.logger import get_logger


logger = get_logger("prediction_pipeline")


# Expected feature columns in the exact order used during training
FEATURE_COLUMNS: List[str] = [
    "Time",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
    "V7",
    "V8",
    "V9",
    "V10",
    "V11",
    "V12",
    "V13",
    "V14",
    "V15",
    "V16",
    "V17",
    "V18",
    "V19",
    "V20",
    "V21",
    "V22",
    "V23",
    "V24",
    "V25",
    "V26",
    "V27",
    "V28",
    "Amount",
]


@dataclass
class PredictionPipelineConfig:
    artifacts_dir: str = os.path.join(os.path.dirname(os.path.dirname(__file__)), "..", "artifacts")
    dnn_model_filename: str = "dnn_model.pkl"
    dnn_scaler_filename: str = "scaler.pkl"
    dnn_threshold: float = 0.5


class PredictionPipeline:
    """
    Loads the trained DNN model and scaler and exposes a simple prediction API.
    """

    def __init__(self, config: PredictionPipelineConfig | None = None) -> None:
        self.config = config or PredictionPipelineConfig()
        self._model = None
        self._scaler = None

    def _load_artifacts(self) -> None:
        if self._model is not None and self._scaler is not None:
            return

        try:
            model_path = os.path.join(self.config.artifacts_dir, self.config.dnn_model_filename)
            scaler_path = os.path.join(self.config.artifacts_dir, self.config.dnn_scaler_filename)

            with open(model_path, "rb") as f:
                self._model = pickle.load(f)
            with open(scaler_path, "rb") as f:
                self._scaler = pickle.load(f)

            logger.info(f"Loaded model from {model_path}")
            logger.info(f"Loaded scaler from {scaler_path}")
        except Exception as e:  # noqa: BLE001
            logger.exception("Error loading prediction artifacts")
            raise wrap_exception("Error loading prediction artifacts", e) from e

    def predict(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """
        Predict fraud probability and label for a single transaction.

        Parameters
        ----------
        features : dict
            Keys should match the columns used during training (except 'Class').
        """
        try:
            self._load_artifacts()
            assert self._model is not None and self._scaler is not None  # for type checkers

            # Build a single-row DataFrame and enforce training column order.
            # Missing values default to 0.0; extra keys are ignored.
            df = pd.DataFrame([features])
            df = df.reindex(columns=FEATURE_COLUMNS)
            df = df.astype(float).fillna(0.0)

            X = df.values
            X_scaled = self._scaler.transform(X)

            proba = float(self._model.predict(X_scaled).ravel()[0])
            prediction = "Fraud" if proba >= self.config.dnn_threshold else "Not Fraud"

            logger.info(f"Prediction made with probability={proba:.4f}, label={prediction}")
            return {"fraud_probability": proba, "fraud_prediction": prediction}
        except Exception as e:  # noqa: BLE001
            logger.exception("Error during prediction")
            raise wrap_exception("Error during prediction", e) from e

