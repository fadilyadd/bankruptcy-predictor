"""Bankruptcy predictor data loader.

Mirrors kaggle.com/fedesoriano/corporate-bankruptcy-prediction structure.
Generates synthetic data (~6800 records, 6 features) if real file not found.
"""
import os
import numpy as np
import pandas as pd

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'corporate_bankruptcy.csv')


def _synthetic_bankruptcy_data(n=6819, seed=42):
    """Generate synthetic data mirroring the corporate bankruptcy dataset structure."""
    rng = np.random.default_rng(seed)
    records = []
    for _ in range(n):
        # 6 core risk features, each 0.0–1.0
        industrial_risk = round(rng.uniform(0.0, 1.0), 3)
        management_risk = round(rng.uniform(0.0, 1.0), 3)
        financial_flexibility = round(rng.uniform(0.0, 1.0), 3)
        credibility = round(rng.uniform(0.0, 1.0), 3)
        competitiveness = round(rng.uniform(0.0, 1.0), 3)
        operating_risk = round(rng.uniform(0.0, 1.0), 3)

        # Target: B=bankruptcy, NB=non-bankruptcy
        risk_score = (
            0.25 * industrial_risk
            + 0.20 * management_risk
            + 0.20 * (1 - financial_flexibility)
            + 0.15 * (1 - credibility)
            + 0.10 * (1 - competitiveness)
            + 0.10 * operating_risk
        )
        # ~35% bankruptcy rate
        is_bankrupt = 'B' if rng.random() < risk_score * 1.4 else 'NB'

        records.append({
            'industrial_risk': industrial_risk,
            'management_risk': management_risk,
            'financial_flexibility': financial_flexibility,
            'credibility': credibility,
            'competitiveness': competitiveness,
            'operating_risk': operating_risk,
            'class': is_bankrupt,
        })
    return pd.DataFrame(records)


def load_data():
    """Load corporate bankruptcy data. Falls back to synthetic generation."""
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
    else:
        print('[loader] Real data not found — generating synthetic dataset (~6800 records)')
        df = _synthetic_bankruptcy_data()
        os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
        df.to_csv(DATA_PATH, index=False)
        print(f'[loader] Saved synthetic data to {DATA_PATH}')

    target_col = 'class'
    feature_cols = [c for c in df.columns if c != target_col]

    X = df[feature_cols].copy()
    y = df[target_col].map({'NB': 0, 'B': 1})

    feature_names = list(X.columns)
    return X, y, feature_names
