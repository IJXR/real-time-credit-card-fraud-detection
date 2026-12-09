# Real-Time Credit Card Fraud Detection

A small scoring demo built with scikit-learn and FastAPI. It uses generated, non-financial transactions; it is not trained on cardholder data and is not suitable for payment decisions.

## What it demonstrates
- Imbalanced binary classification on reproducible synthetic data
- Preprocessing and model fitting in one scikit-learn pipeline
- Precision, recall, F1, ROC AUC, and average precision reporting
- JSON scoring endpoint with an explicit threshold

## Run locally
Python 3.10+ is recommended.

```bash
python -m venv .venv
# Activate the environment, then:
pip install -r requirements.txt
python fraud_demo.py train
python fraud_demo.py serve
```

The API runs at http://127.0.0.1:8000. Visit /docs for an interactive request form. The model is generated locally when the API starts.

Example request:
```json
{"amount":420.50,"hour":2,"merchant_risk":0.82,"transactions_last_hour":5}
```

## Limitations
Synthetic results do not demonstrate real-world performance. A real deployment would require representative, authorized data; time-aware validation; calibration; monitoring for drift and latency; security review; and human review of high-risk cases. No real card data is included.

## Files
- `fraud_demo.py` — data generation, training, evaluation, and scoring API
- `requirements.txt` — Python dependencies
