"""XGBoost model for bankruptcy prediction."""
import os
import logging
import joblib
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, precision_score, recall_score

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'bankruptcy_model.pkl')


class BankruptcyModel:
    def __init__(self):
        self.model = None

    def train(self, X, y, feature_names=None):
        """Train an XGBoost binary classifier."""
        logger.info('Splitting data (80/20 train/test)...')
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        params = {
            'objective': 'binary:logistic',
            'eval_metric': 'auc',
            'max_depth': 6,
            'learning_rate': 0.05,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42,
            'verbosity': 0,
        }

        dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feature_names)
        dtest = xgb.DMatrix(X_test, label=y_test, feature_names=feature_names)

        logger.info('Training XGBoost...')
        self.model = xgb.train(
            params,
            dtrain,
            num_boost_round=300,
            evals=[(dtrain, 'train'), (dtest, 'val')],
            early_stopping_rounds=30,
            verbose_eval=50,
        )

        y_proba = self.model.predict(dtest)
        y_pred = (y_proba >= 0.5).astype(int)

        metrics = {
            'roc_auc': round(roc_auc_score(y_test, y_proba), 4),
            'accuracy': round(accuracy_score(y_test, y_pred), 4),
            'f1': round(f1_score(y_test, y_pred), 4),
            'precision': round(precision_score(y_test, y_pred), 4),
            'recall': round(recall_score(y_test, y_pred), 4),
        }

        logger.info(f'Test ROC-AUC: {metrics["roc_auc"]}')
        logger.info(f'Test Accuracy: {metrics["accuracy"]}')
        logger.info(f'Test F1 Score: {metrics["f1"]}')
        logger.info(f'Test Precision: {metrics["precision"]}')
        logger.info(f'Test Recall: {metrics["recall"]}')

        # Save model
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        joblib.dump({'model': self.model, 'feature_names': feature_names}, MODEL_PATH)
        logger.info(f'Model saved to {MODEL_PATH}')

        return metrics

    def predict(self, X):
        """Predict class labels (0/1)."""
        if self.model is None:
            raise ValueError('Model not loaded. Call train() or load() first.')
        dmatrix = xgb.DMatrix(X, feature_names=self.model.feature_names)
        return (self.model.predict(dmatrix) >= 0.5).astype(int)

    def predict_proba(self, X):
        """Predict class probabilities."""
        if self.model is None:
            raise ValueError('Model not loaded. Call train() or load() first.')
        dmatrix = xgb.DMatrix(X, feature_names=self.model.feature_names)
        return self.model.predict(dmatrix)

    def load(self):
        """Load model from disk."""
        if not os.path.exists(MODEL_PATH):
            return False
        artifact = joblib.load(MODEL_PATH)
        self.model = artifact['model']
        return True
