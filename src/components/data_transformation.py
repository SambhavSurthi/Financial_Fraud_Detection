from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.exception import wrap_exception
from src.logger import get_logger


logger = get_logger("data_transformation")


@dataclass
class DataTransformationConfig:
    """
    Configuration for data preprocessing.

    - Separates features/target
    - Applies StandardScaler to numerical features
    - Provides optional simple SMOTE-style oversampling for fraud class
    """

    use_smote: bool = False
    smote_k_neighbors: int = 5


class SimpleSmote:
    """
    Lightweight SMOTE-style oversampler implemented with NumPy only.

    This is intentionally minimal to avoid extra dependencies while still
    demonstrating the SMOTE concept for interviews.
    """

    def __init__(self, k_neighbors: int = 5) -> None:
        self.k_neighbors = k_neighbors

    def fit_resample(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        from sklearn.neighbors import NearestNeighbors

        minority_mask = y == 1
        X_minority = X[minority_mask]
        X_majority = X[~minority_mask]

        n_minority = X_minority.shape[0]
        n_majority = X_majority.shape[0]

        if n_minority == 0:
            return X, y

        n_synthetic = n_majority - n_minority
        if n_synthetic <= 0:
            return X, y

        logger.info(f"Applying Simple SMOTE: minority={n_minority}, majority={n_majority}, synth={n_synthetic}")

        nn = NearestNeighbors(n_neighbors=min(self.k_neighbors, n_minority))
        nn.fit(X_minority)
        neighbors = nn.kneighbors(X_minority, return_distance=False)

        rng = np.random.default_rng(42)
        synth_samples = []

        for _ in range(n_synthetic):
            idx = rng.integers(0, n_minority)
            x_i = X_minority[idx]
            neighbor_idx = rng.choice(neighbors[idx])
            x_n = X_minority[neighbor_idx]
            lam = rng.random()
            synth_samples.append(x_i + lam * (x_n - x_i))

        X_synth = np.asarray(synth_samples)
        y_synth = np.ones(X_synth.shape[0], dtype=y.dtype)

        X_resampled = np.vstack([X, X_synth])
        y_resampled = np.concatenate([y, y_synth])
        return X_resampled, y_resampled


class DataTransformation:
    def __init__(self, config: DataTransformationConfig | None = None) -> None:
        self.config = config or DataTransformationConfig()
        self.scaler = StandardScaler()
        self.smote = SimpleSmote(k_neighbors=self.config.smote_k_neighbors)

    def fit_transform(
        self, df: pd.DataFrame, target_col: str = "Class"
    ) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
        """
        Fit StandardScaler on training data and optionally apply SMOTE-like oversampling.
        """
        try:
            logger.info("Starting data transformation (fit_transform)")
            X = df.drop(columns=[target_col]).values
            y = df[target_col].values

            X_scaled = self.scaler.fit_transform(X)
            logger.info(f"Scaled features with shape={X_scaled.shape}")

            if self.config.use_smote:
                X_scaled, y = self.smote.fit_resample(X_scaled, y)
                logger.info(f"After Simple SMOTE resampling shape={X_scaled.shape}")

            return X_scaled, y, self.scaler
        except Exception as e:  # noqa: BLE001
            logger.exception("Error during fit_transform")
            raise wrap_exception("Error during data transformation", e) from e

    def transform(self, df: pd.DataFrame, target_col: str | None = "Class") -> Tuple[np.ndarray, np.ndarray | None]:
        """
        Transform data using a previously fitted scaler.
        """
        try:
            logger.info("Starting data transformation (transform)")
            if target_col is not None and target_col in df.columns:
                X = df.drop(columns=[target_col]).values
                y = df[target_col].values
            else:
                X = df.values
                y = None
            X_scaled = self.scaler.transform(X)
            return X_scaled, y
        except Exception as e:  # noqa: BLE001
            logger.exception("Error during transform")
            raise wrap_exception("Error during data transformation", e) from e

