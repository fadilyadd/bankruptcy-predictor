"""Training pipeline for bankruptcy prediction."""
import logging
from src.loader import load_data
from src.models import BankruptcyModel

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


class Pipeline:
    def __init__(self):
        self.model = BankruptcyModel()

    def run(self):
        """Run full training pipeline and return metrics."""
        logger.info('=== Bankruptcy Prediction Pipeline ===')

        X, y, feature_names = load_data()
        logger.info(f'Dataset: {X.shape[0]} samples, {X.shape[1]} features')
        logger.info(f'Features: {feature_names}')
        logger.info(f'Target distribution: NB(0)={sum(y==0)}, B(1)={sum(y==1)}')

        metrics = self.model.train(X, y, feature_names=feature_names)

        return {
            'project': 'bankruptcy-predictor',
            'model': 'XGBoost',
            'n_samples': int(X.shape[0]),
            'n_features': int(X.shape[1]),
            'features': feature_names,
            'metrics': metrics,
        }
