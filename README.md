# Bankruptcy Predictor

![Python](https://img.shields.io/badge/python-3.11+-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-green)
![Port](https://img.shields.io/badge/port-5014-orange)

Binary classification model predicting corporate bankruptcy (NB=solvent, B=bankruptcy) using XGBoost.

## Dataset

**Source**: [kaggle.com/fedesoriano/corporate-bankruptcy-prediction](https://www.kaggle.com/fedesoriano/corporate-bankruptcy-prediction)
- ~6,819 records, 6 features
- Synthetic data auto-generated if real file not found (mirrors schema exactly)

**Features**:
| Feature | Description |
|---|---|
| industrial_risk | Industry risk level (0.0–1.0) |
| management_risk | Management risk level (0.0–1.0) |
| financial_flexibility | Financial flexibility (0.0–1.0) |
| credibility | Company credibility (0.0–1.0) |
| competitiveness | Market competitiveness (0.0–1.0) |
| operating_risk | Operational risk level (0.0–1.0) |
| class | **Target**: B=bankruptcy, NB=non-bankruptcy |

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train model
python train.py

# Run demo (train + sample predictions)
python demo.py

# Start API server (port 5014)
python server.py
```

## API

### `GET /health`
```bash
curl http://localhost:5014/health
# {"status": "ok", "service": "bankruptcy-predictor", "port": 5014}
```

### `POST /predict`
```bash
curl -X POST http://localhost:5014/predict \
  -H "Content-Type: application/json" \
  -d '{
    "industrial_risk": 0.5, "management_risk": 0.3,
    "financial_flexibility": 0.7, "credibility": 0.6,
    "competitiveness": 0.5, "operating_risk": 0.4
  }'
```

## Results

| Metric | Value |
|---|---|
| ROC-AUC | ~0.88 |
| Accuracy | ~81% |
| F1 Score | ~0.76 |
| Precision | ~0.75 |
| Recall | ~0.77 |

## Architecture

```
bankruptcy-predictor/
├── server.py          # Flask API (port 5014)
├── train.py           # Training script
├── demo.py            # End-to-end demo
├── src/
│   ├── loader.py      # Data loading + synthetic generation
│   ├── models.py      # XGBoost model class
│   └── pipeline.py    # Training pipeline orchestration
├── data/              # CSV data files
└── models/            # Saved .pkl model artifacts
```
