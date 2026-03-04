from __future__ import annotations

from flask import Flask, jsonify, render_template, request

from src.exception import FraudDetectionException
from src.logger import get_logger
from src.pipeline.prediction_pipeline import PredictionPipeline


logger = get_logger("flask_app")

app = Flask(__name__)
prediction_pipeline = PredictionPipeline()


@app.route("/", methods=["GET"])
def index() -> str:
    """
    Render a simple frontend for submitting transactions and viewing predictions.
    """
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health() -> tuple[dict, int]:
    return {"status": "ok"}, 200


@app.route("/predict", methods=["POST"])
def predict() -> tuple[dict, int]:
    """
    Predict fraud probability and label for a given transaction.

    Supports both JSON API clients and HTML form submissions.
    """
    try:
        if request.is_json:
            payload = request.get_json(force=True) or {}
        else:
            # Convert form fields into a flat dict; values are strings and will be
            # cast by the model/scaler as needed.
            payload = {k: v for k, v in request.form.items()}

        if not isinstance(payload, dict) or not payload:
            return jsonify({"error": "Invalid or empty payload"}), 400

        logger.info(f"Received prediction request with keys: {list(payload.keys())}")
        result = prediction_pipeline.predict(payload)
        return jsonify(result), 200
    except FraudDetectionException as e:
        logger.exception("Handled FraudDetectionException during prediction")
        return jsonify({"error": str(e)}), 500
    except Exception as e:  # noqa: BLE001
        logger.exception("Unhandled exception during prediction")
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

