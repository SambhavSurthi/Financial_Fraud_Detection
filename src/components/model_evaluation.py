from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    auc,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.logger import get_logger


logger = get_logger("model_evaluation")


@dataclass
class EvaluationResult:
    metrics: Dict[str, float]
    confusion_matrix: np.ndarray
    best_threshold: float


class ModelEvaluator:
    """
    Utility class for evaluating binary fraud detection models.
    """

    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        threshold: float | None = None,
        plot: bool = True,
    ) -> EvaluationResult:
        if threshold is None:
            threshold = self._find_best_threshold(y_true, y_pred_proba)
        y_pred = (y_pred_proba >= threshold).astype(int)

        roc_auc = roc_auc_score(y_true, y_pred_proba)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
        cm = confusion_matrix(y_true, y_pred)

        metrics = {"roc_auc": roc_auc, "precision": precision, "recall": recall, "f1": f1}
        logger.info(f"Evaluation metrics: {metrics}, threshold={threshold:.4f}")

        if plot:
            self._plot_roc(y_true, y_pred_proba)
            self._plot_pr(y_true, y_pred_proba)
            self._plot_confusion_matrix(cm)

        return EvaluationResult(metrics=metrics, confusion_matrix=cm, best_threshold=float(threshold))

    def _find_best_threshold(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
        precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
        f1_scores = 2 * precision * recall / (precision + recall + 1e-8)
        best_idx = int(np.argmax(f1_scores))
        if best_idx == len(thresholds):
            best_idx = len(thresholds) - 1
        return float(thresholds[best_idx])

    def _plot_roc(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> None:
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, label=f"ROC curve (area = {roc_auc:.3f})")
        plt.plot([0, 1], [0, 1], "k--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.show()

    def _plot_pr(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> None:
        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
        pr_auc = auc(recall, precision)
        plt.figure(figsize=(6, 5))
        plt.plot(recall, precision, label=f"PR curve (area = {pr_auc:.3f})")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curve")
        plt.legend(loc="lower left")
        plt.tight_layout()
        plt.show()

    def _plot_confusion_matrix(self, cm: np.ndarray) -> None:
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        fig, ax = plt.subplots(figsize=(4, 4))
        disp.plot(ax=ax, cmap="Blues", colorbar=False)
        plt.title("Confusion Matrix")
        plt.tight_layout()
        plt.show()

