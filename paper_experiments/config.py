"""Every fixed setting of the paper experiments. No hyperparameter is tuned."""
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SNAPSHOT_DIR = REPO / 'data' / 'snapshot'
SP500_SNAPSHOT_DIR = REPO / 'data' / 'snapshot_sp500'
RESULTS_DIR = REPO / 'results' / 'paper'
PARTS_DIR = RESULTS_DIR / 'predictions_parts'
TABLES_DIR = RESULTS_DIR / 'tables'
FIGURES_DIR = RESULTS_DIR / 'figures'

TICKERS = ['AMZN', 'AAPL', 'MSFT', 'GOOGL', 'META', 'NVDA', 'TSLA', 'NFLX', 'AMD', 'INTC']
MARKET = '^GSPC'
VIX = '^VIX'
START = '2013-01-02'
END_INCLUSIVE = '2026-12-11'

# Walk-forward protocol
FIRST_TRAIN_DAYS = 1260
BLOCK_DAYS = 63
VAL_DAYS = 126
SEEDS = [0, 1, 2]
FOUNDATION_WINDOW_START = '2025-10-01'  # TimesFM 2.5 released September 2025

# Features
N_RETURN_LAGS = 20
N_MARKET_LAGS = 5
SEQ_LEN = 128

MODEL_SETTINGS = {
    'zero': {},
    'hist_mean': {},
    'arima': {'implementation': 'statsforecast AutoARIMA', 'season_length': 1,
              'refit': 'every block', 'update': 'one-step forward filter inside the block'},
    'rf_gpu': {'implementation': 'xgboost XGBRegressor random-forest mode (num_parallel_tree)', 'device': 'cuda',
               'n_trees': 100, 'colsample_bynode': 'floor(sqrt(p))/p', 'subsample': 0.632, 'max_depth': 12,
               'learning_rate': 1.0, 'n_rounds': 1, 'min_child_weight': 1, 'reg_lambda': 1e-5},
    'rf_cpu': {'implementation': 'sklearn RandomForestRegressor', 'n_estimators': 100, 'max_features': 'sqrt',
               'max_samples': 0.632, 'max_depth': 12, 'bootstrap': True, 'n_jobs': -1},
    'xgb': {'implementation': 'xgboost XGBRegressor', 'device': 'cuda', 'tree_method': 'hist',
            'n_estimators': 2000, 'learning_rate': 0.03, 'max_depth': 4, 'early_stopping_rounds': 50,
            # same values as the earlier XGBoost notebook
            'min_child_weight': 5, 'subsample': 0.8, 'colsample_bytree': 0.5},
    'lstm': {'layers': 2, 'hidden': 64, 'dropout': 0.2, 'optimizer': 'AdamW', 'lr': 1e-3, 'weight_decay': 0.01,
             'max_epochs': 40, 'patience': 8, 'batch_size': 128, 'window': SEQ_LEN, 'grad_clip': 1.0},
    'transformer': {'layers': 4, 'd_model': 192, 'heads': 6, 'ff': 768, 'dropout': 0.1,
                    'attention': 'local, each day sees itself and one neighbour on each side',
                    'head': 'last-day vector joined with mean over window -> 1 output',
                    'optimizer': 'AdamW', 'lr': 3e-4, 'weight_decay': 0.01, 'max_epochs': 40, 'patience': 8,
                    'batch_size': 128, 'window': SEQ_LEN, 'grad_clip': 1.0},
    'timesfm': {'checkpoint': 'google/timesfm-2.5-200m-pytorch', 'package': 'timesfm==3.0.2', 'mode': 'zero-shot',
                'context': 512, 'horizon': 1, 'normalize_inputs': True, 'force_flip_invariance': True,
                'infer_is_positive': False},
}

# Which feature sets and seeds each model runs with
RUN_PLAN = {
    'zero': (['-'], [0]),
    'hist_mean': (['-'], [0]),
    'arima': (['-'], [0]),
    'rf_gpu': (['A', 'B'], SEEDS),
    'rf_cpu': (['A', 'B'], SEEDS),
    'xgb': (['A', 'B'], SEEDS),
    'lstm': (['B'], SEEDS),
    'transformer': (['B'], SEEDS),
    'timesfm': (['-'], [0]),
}

MODEL_NAMES = {
    'zero': 'Zero return (random walk)', 'hist_mean': 'Historical mean', 'arima': 'ARIMA',
    'rf_gpu': 'Random Forest (GPU)', 'rf_cpu': 'Random Forest Regressor (CPU)', 'xgb': 'XGBoost (GPU)',
    'lstm': 'LSTM (GPU)', 'transformer': 'Transformer (GPU)', 'timesfm': 'TimesFM 2.5 (zero-shot, GPU)',
}

BACKTEST_COSTS_BPS = [0, 5, 10, 20]
TRADING_DAYS = 252
