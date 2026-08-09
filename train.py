#!/usr/bin/env python3
"""Train the bankruptcy prediction model and save to models/."""
from src.pipeline import Pipeline

if __name__ == '__main__':
    pipeline = Pipeline()
    result = pipeline.run()
    print('\n=== Training Complete ===')
    print(f"Project : {result['project']}")
    print(f"Model   : {result['model']}")
    print(f"Samples : {result['n_samples']}")
    print(f"Features: {result['n_features']}")
    print(f"Metrics : {result['metrics']}")
