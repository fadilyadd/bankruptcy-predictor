#!/usr/bin/env python3
"""Flask API server for bankruptcy prediction. Port 5014."""
import os
import sys
import logging

from flask import Flask, request, jsonify

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models import BankruptcyModel
from src.pipeline import Pipeline

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)

PORT = 5014
MODEL = BankruptcyModel()


def ensure_model():
    """Load model from disk; auto-train if missing."""
    if MODEL.load():
        logger.info('Model loaded from disk.')
    else:
        logger.info('No saved model found — auto-training...')
        pipeline = Pipeline()
        pipeline.run()
        MODEL.load()


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'service': 'bankruptcy-predictor', 'port': PORT})


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No JSON body provided'}), 400

        required = ['industrial_risk', 'management_risk', 'financial_flexibility',
                    'credibility', 'competitiveness', 'operating_risk']

        missing = [f for f in required if f not in data]
        if missing:
            return jsonify({'error': f'Missing fields: {missing}'}), 400

        import pandas as pd
        df = pd.DataFrame([data])

        prob = float(MODEL.predict_proba(df)[0])
        pred = int(MODEL.predict(df)[0])

        return jsonify({
            'prediction': pred,
            'prediction_label': 'BANKRUPTCY' if pred == 1 else 'SOLVENT',
            'bankruptcy_probability': round(prob, 4),
            'model': 'XGBoost',
        })
    except Exception as e:
        logger.exception('Prediction error')
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    ensure_model()
    logger.info(f'Starting server on 0.0.0.0:{PORT}')
    app.run(host='0.0.0.0', port=PORT, debug=False)
