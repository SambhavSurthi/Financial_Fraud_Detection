# Financial Fraud Detection with Deep Learning

This project implements a **resume-ready, production-style credit card fraud detection system** using **TensorFlow + Keras** with:

- **Feedforward Deep Neural Network (DNN)**
- **Autoencoder-based anomaly detection**

It is deliberately kept **understandable for interviews** while still following **clean software engineering practices**.

## Project Structure

- `notebooks/` – research and experimentation (EDA, preprocessing, models)
- `src/`
  - `components/`
    - `data_ingestion.py` – loads raw CSV, creates train/test splits
    - `data_transformation.py` – scaling, class imbalance handling, Simple SMOTE
    - `model_trainer.py` – TensorFlow/Keras DNN trainer with MLflow tracking
    - `autoencoder_trainer.py` – autoencoder anomaly detection trainer with MLflow
    - `model_evaluation.py` – metrics, ROC/PR curves, confusion matrix
  - `pipeline/`
    - `training_pipeline.py` – orchestrates full training (DNN + autoencoder)
    - `prediction_pipeline.py` – loads artifacts and serves predictions
  - `logger.py` – centralized logging (`timestamp | stage | level | message`)
  - `exception.py` – custom exception type for pipeline-wide error handling
- `artifacts/` – trained models, scalers, and derived datasets (created at runtime)
- `app.py` – Flask API exposing `POST /predict`
- `main.py` – entrypoint to run the end-to-end training pipeline
- `requirements.txt` – minimal dependencies (no unnecessary advanced libraries)

## Models

- **DNN classifier (Keras Sequential)**
  - Dense(64, relu) → Dropout(0.3) → Dense(32, relu) → Dropout(0.3) → Dense(1, sigmoid)
  - Handles class imbalance via **class weights**
  - Evaluated with **ROC-AUC, Precision, Recall, F1, Confusion Matrix**
  - Threshold tuning to reduce false negatives

- **Autoencoder anomaly detector**
  - Trained only on **normal (non-fraud)** transactions
  - Architecture: Dense(16) → Dense(8) → Dense(16) → Output
  - Uses **MSE reconstruction error** to flag anomalies
  - Evaluated with **ROC-AUC, Precision, Recall**

Both models are tracked with **MLflow** and saved using **pickle** into the `artifacts/` directory.

## Flask API

- Endpoint: `POST /predict`
- Request JSON body: transaction features (same schema as training features, excluding `Class`)
- Response:

```json
{
  "fraud_probability": 0.92,
  "fraud_prediction": "Fraud"
}
```

The API:

- Loads the trained DNN model and scaler from `artifacts/`
- Applies the same preprocessing as training
- Returns a human-readable prediction and probability

## Running the Project

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Place `creditcard.csv` in the project root (or adjust the path in `data_ingestion.py`).

3. Run training (DNN + autoencoder):

```bash
python main.py
```

4. Start the Flask service:

```bash
python app.py
```

