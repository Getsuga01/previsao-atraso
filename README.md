# Previsão de Atraso de Entrega

ML Pipeline for predicting delivery delay risk at purchase time using Brazilian e-commerce data (Olist).

## Overview

This project implements a production-ready ML pipeline that predicts whether a delivery will be delayed (>3 days past estimated delivery) at the moment of purchase. The pipeline includes:

- **Data Engineering**: Temporal feature engineering with strict no-leakage guarantees
- **Model Training**: LightGBM with MLflow tracking and Model Registry
- **Serving**: FastAPI with model caching and confidence calibration
- **Monitoring**: Evidently drift detection with daily reports
- **Retraining**: Monthly Prefect flows with champion/challenger promotion

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Olist     │────▶│  Feature    │────▶│  Training   │
│   Raw CSVs  │     │  Engineering│     │  (LightGBM) │
└─────────────┘     └─────────────┘     └──────┬──────┘
                                               │
                    ┌─────────────┐     ┌──────▼──────┐
                    │ Monitoring  │◀───▶│ MLflow      │
                    │ (Evidently) │     │ Registry    │
                    └─────────────┘     └──────┬──────┘
                                               │
                    ┌─────────────┐     ┌──────▼──────┐
                    │  Retraining │────▶│  Serving    │
                    │  (Prefect)  │     │  (FastAPI)  │
                    └─────────────┘     └─────────────┘
```

## Quick Start

### Prerequisites

- Python 3.11+
- Docker & Docker Compose
- Kaggle API credentials (for data download)

### 1. Clone and Setup

```bash
cd previsao-atraso
cp .env.example .env
# Edit .env with your Kaggle credentials
```

### 2. Start Infrastructure

```bash
docker compose up -d
```

This starts:
- PostgreSQL (feature store) on port 5432
- MinIO (artifact storage) on ports 9000/9001
- MLflow on port 5000
- Prefect on port 4200

### 3. Download Data

```bash
# Option A: Using Kaggle API (requires credentials in .env)
python scripts/download_data.py

# Option B: Manual download
# 1. Download from https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
# 2. Extract all 8 CSVs to data/raw/
```

### 4. Run Feature Engineering

```bash
python -m previsao_atraso.features.engineering
```

### 5. Train Model

```bash
python -m previsao_atraso.training.trainer
```

### 6. Start API

```bash
python -m previsao_atraso.main
# Or with uvicorn directly:
uvicorn previsao_atraso.main:app --host 0.0.0.0 --port 8000 --reload
```

### 7. Test Prediction

```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "customer_state": "SP",
    "product_category": "bed_bath_table",
    "price": 150.0,
    "freight_value": 25.0,
    "payment_type": "credit_card",
    "seller_id": "seller_123"
  }'
```

## Project Structure

```
previsao-atraso/
├── src/previsao_atraso/
│   ├── __init__.py
│   ├── config.py              # Settings management
│   ├── main.py                # FastAPI app entry point
│   ├── features/
│   │   ├── engineering.py     # Feature engineering pipeline
│   │   ├── validation.py      # Data validation
│   │   └── store.py           # Feature store (PostgreSQL)
│   ├── training/
│   │   ├── trainer.py         # LightGBM training
│   │   ├── registry.py        # MLflow model registry
│   │   └── baseline.py        # Logistic regression baseline
│   ├── serving/
│   │   ├── predictor.py       # Model loading & prediction
│   │   ├── api.py             # FastAPI routes
│   │   └── schemas.py         # Pydantic models
│   ├── monitoring/
│   │   ├── drift.py           # Evidently drift detection
│   │   ├── reports.py         # Report generation
│   │   └── scheduler.py       # Prefect monitoring flows
│   ├── retraining/
│   │   ├── pipeline.py        # Retraining logic
│   │   └── scheduler.py       # Monthly Prefect flow
│   └── e2e/
│       └── test_e2e.py        # End-to-end tests
├── tests/
│   ├── test_health.py
│   ├── test_features.py
│   ├── test_training.py
│   ├── test_serving.py
│   ├── test_monitoring.py
│   └── test_retraining.py
├── scripts/
│   ├── download_data.py       # Kaggle data download
│   ├── demo.py                # Demo script
│   └── generate_sample_predictions.py
├── sql/
│   └── init_feature_store.sql # DB initialization
├── prefect/flows/             # Prefect flow definitions
├── data/
│   ├── raw/                   # Raw CSVs (gitignored)
│   └── processed/             # Parquet features (gitignored)
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
├── .env.example
└── README.md
```

## Key Design Decisions

### Temporal Split (No Data Leakage)

- **Train**: Orders with `order_purchase_timestamp < 2018-06-01`
- **Test**: Orders with `order_purchase_timestamp >= 2018-06-01`
- Seller metrics computed ONLY from orders before each purchase
- No target-derived features

### Features (Available at Purchase Time)

| Category | Features |
|----------|----------|
| Customer | state, city, historical order count, avg ticket |
| Product | category, weight, dimensions, price percentile |
| Order | price, freight, payment type, installments |
| Seller | historical orders, avg delivery days, delay rate, cancellation rate |

### Target

- **Binary**: `delayed = (actual_delivery - estimated_delivery) > 3 days`
- **Regression**: `delay_days = max(0, actual - estimated)`

### Model

- LightGBM with early stopping (50 rounds)
- Categorical feature handling
- MLflow tracking: params, metrics, feature importance
- Champion/Challenger in Model Registry

## Monitoring

Daily Evidently reports check:
- **Data Drift**: PSI per feature (alert if > 0.1)
- **Target Drift**: Distribution shift in predictions
- **Model Performance**: AUC, PR-AUC when ground truth available

Reports stored in MinIO, accessible via MLflow UI.

## Retraining

Monthly Prefect flow:
1. Fetch new labeled orders since last training
2. Require >1000 new orders
3. Run feature engineering on new data
4. Train challenger model
5. Evaluate on holdout test set
6. Promote if `AUC_challenger - AUC_champion > 0.01`
7. Auto-rollback if production degradation detected

## API Reference

### POST /api/v1/predict

**Request:**
```json
{
  "customer_state": "SP",
  "customer_city": "sao paulo",
  "product_category": "bed_bath_table",
  "price": 150.0,
  "freight_value": 25.0,
  "payment_type": "credit_card",
  "payment_installments": 1,
  "seller_id": "seller_123"
}
```

**Response:**
```json
{
  "order_id": "pred_abc123",
  "risk_score": 0.73,
  "predicted_delay_days": 5.2,
  "confidence": "high",
  "model_version": "v3"
}
```

### GET /health

Returns `{"status": "ok"}` for health checks.

## Development

### Install Dependencies

```bash
pip install -e .[dev]
```

### Run Tests

```bash
pytest -v
```

### Lint & Format

```bash
ruff check src tests
ruff format src tests
mypy src
```

### Pre-commit

```bash
pre-commit install
pre-commit run --all-files
```

## Data License

The Olist Brazilian E-commerce dataset is licensed for **research and educational purposes only**. Commercial use requires permission from Olist.

Source: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make changes with tests
4. Run full test suite: `pytest -q`
5. Submit PR

## Changelog

See [CHANGELOG.md](CHANGELOG.md) for version history.