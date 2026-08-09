#!/usr/bin/env python3
"""Demo: run the bankruptcy prediction pipeline end-to-end."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.pipeline import Pipeline
from src.models import BankruptcyModel
from src.loader import load_data
import pandas as pd

if __name__ == '__main__':
    print('=' * 60)
    print(' BANKRUPTCY PREDICTOR — DEMO ')
    print('=' * 60)

    # 1. Run training pipeline
    pipeline = Pipeline()
    result = pipeline.run()

    print('\n=== Pipeline Results ===')
    for k, v in result.items():
        print(f'  {k}: {v}')

    # 2. Load model and run sample predictions
    model = BankruptcyModel()
    model.load()
    X, y, _ = load_data()

    sample = X.sample(5, random_state=7)
    preds = model.predict(sample)
    probas = model.predict_proba(sample)

    print('\n=== Sample Predictions ===')
    for i, (idx, row) in enumerate(sample.iterrows()):
        label = 'BANKRUPTCY' if preds[i] == 1 else 'SOLVENT'
        prob = probas[i]
        print(f'  [{i+1}] prob={prob:.3f}  →  {label}')
        print(f'      ind_risk={row["industrial_risk"]:.3f}, '
              f'mgmt_risk={row["management_risk"]:.3f}, '
              f'fin_flex={row["financial_flexibility"]:.3f}, '
              f'cred={row["credibility"]:.3f}, '
              f'comp={row["competitiveness"]:.3f}, '
              f'op_risk={row["operating_risk"]:.3f}')

    print('\n=== DEMO COMPLETE ===')
