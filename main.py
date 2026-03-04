from __future__ import annotations

import os
import sys

# Ensure this project's src package is resolved before any similarly named packages.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.logger import get_logger
from src.pipeline.training_pipeline import TrainingPipeline, TrainingPipelineConfig


logger = get_logger("main")


def run_training(use_smote: bool = False) -> None:
    config = TrainingPipelineConfig(use_smote=use_smote)
    pipeline = TrainingPipeline(pipeline_config=config)
    results = pipeline.run()
    logger.info(f"Training results: {results}")


if __name__ == "__main__":
    # Enable Simple SMOTE-style oversampling on top of class weights
    # to improve minority class recall and ROC-AUC.
    run_training(use_smote=True)

