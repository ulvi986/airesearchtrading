"""GPU Random Forest for the *_gpu.py scripts.

scikit-learn's RandomForestRegressor only runs on the CPU. This module gives a
drop-in replacement with the same constructor arguments, built on XGBoost's
random forest mode, which trains on an NVIDIA GPU (CUDA). If no GPU is found
it falls back to the CPU.

Mapping from scikit-learn settings:
    n_estimators=100     -> 100 trees grown in parallel in one round (num_parallel_tree)
    max_features='sqrt'  -> each split sees sqrt(n_features) random features (colsample_bynode)
    bootstrap sampling   -> each tree sees a random 63.2% of the rows (subsample)
    fully grown trees    -> deep trees (max_depth=12 = up to 4096 leaves, min_child_weight=1)
    average of the trees -> learning_rate=1, a single round, no shrinkage
"""
import warnings

import numpy as np
import xgboost as xgb

# Predicting with CPU numpy data on a GPU model only triggers a speed warning
warnings.filterwarnings('ignore', message='.*Falling back to prediction using DMatrix.*')


def select_device():
    try:
        test = xgb.XGBRegressor(n_estimators=1, tree_method='hist', device='cuda')
        test.fit(np.zeros((2, 1)), np.zeros(2))
        return 'cuda'
    except Exception:
        return 'cpu'


DEVICE = select_device()
print('GPU Random Forest device:', DEVICE)


class RandomForestRegressor:

    def __init__(self, n_estimators=100, max_features='sqrt', random_state=None, n_jobs=None):
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.random_state = random_state if random_state is not None else 0
        self.n_jobs = n_jobs  # unused on GPU, kept for the same signature
        self.model = None

    def _feature_fraction(self, n_features):
        if self.max_features == 'sqrt':
            return max(1, int(np.sqrt(n_features))) / n_features
        if isinstance(self.max_features, float):
            return self.max_features
        return 1.0

    def fit(self, X, y):
        self.model = xgb.XGBRegressor(
            n_estimators=1,
            num_parallel_tree=self.n_estimators,
            learning_rate=1.0,
            subsample=0.632,
            colsample_bynode=self._feature_fraction(X.shape[1]),
            max_depth=12,
            min_child_weight=1,
            reg_lambda=1e-5,
            tree_method='hist',
            device=DEVICE,
            random_state=self.random_state,
        )
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)
