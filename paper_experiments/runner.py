"""Walk-forward runner: block x ticker x model x feature set x seed.

    python -m paper_experiments.runner --models zero,hist_mean,arima
    python -m paper_experiments.runner --models rf_gpu,rf_cpu,xgb
    python -m paper_experiments.runner --models lstm,transformer --seeds 0,1,2

Each (model, feature set, seed, ticker) is written to its own part file, so a run can be
stopped and resumed. Existing parts are skipped unless --overwrite is given.
"""
import argparse
import json
import time

import pandas as pd

from . import config as C
from .data import aligned_frames, load_prices
from .features import build_all
from .models import get_model
from .splits import walk_forward_blocks


def part_path(model, fs, seed, ticker):
    return C.PARTS_DIR / f'{model}__{fs}__s{seed}__{ticker}.parquet'


def run(models, tickers=C.TICKERS, seeds=None, feature_sets=None, overwrite=False, verbose=True):
    C.PARTS_DIR.mkdir(parents=True, exist_ok=True)
    data = build_all(aligned_frames(load_prices(), tickers))
    for name in models:
        plan_fs, plan_seeds = C.RUN_PLAN[name]
        fsets = [f for f in plan_fs if feature_sets is None or f in feature_sets or f == '-']
        sds = [s for s in plan_seeds if seeds is None or s in seeds]
        model = get_model(name)
        for fs in fsets:
            for seed in sds:
                for t in tickers:
                    path = part_path(name, fs, seed, t)
                    if path.exists() and not overwrite:
                        continue
                    td = data[t]
                    blocks = walk_forward_blocks(len(td.y))
                    t0 = time.perf_counter()
                    results = model.run_ticker(td, blocks, fs if fs != '-' else 'B', seed)
                    rows = []
                    for b, r in zip(blocks, results):
                        idx = slice(b.test_start, b.test_end)
                        rows.append(pd.DataFrame({
                            'date': td.dates[idx], 'ticker': t, 'block': b.number, 'model': name,
                            'feature_set': fs, 'seed': seed, 'y_true': td.y[idx], 'y_pred': r.pred,
                            'fit_s': r.fit_s, 'pred_s': r.pred_s}))
                    df = pd.concat(rows, ignore_index=True)
                    if df['y_pred'].isna().any():
                        raise ValueError(f'NaN predictions: {name} {fs} {seed} {t}')
                    df.to_parquet(path, index=False)
                    if verbose:
                        extra = ''
                        if hasattr(model, 'last_epochs') and model.last_epochs:
                            extra = f' | epochs mean {sum(model.last_epochs) / len(model.last_epochs):.1f}'
                            model.last_epochs.clear()
                        print(f'{name:12s} {fs} seed {seed} {t:5s} | fit {df.groupby("block")["fit_s"].first().sum():7.1f}s '
                              f'| wall {time.perf_counter() - t0:7.1f}s{extra}', flush=True)
    write_config()


def write_config():
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cfg = {k: getattr(C, k) for k in ['TICKERS', 'MARKET', 'VIX', 'START', 'END_INCLUSIVE', 'FIRST_TRAIN_DAYS',
                                      'BLOCK_DAYS', 'VAL_DAYS', 'SEEDS', 'FOUNDATION_WINDOW_START',
                                      'N_RETURN_LAGS', 'N_MARKET_LAGS', 'SEQ_LEN', 'MODEL_SETTINGS',
                                      'BACKTEST_COSTS_BPS']}
    cfg['RUN_PLAN'] = {k: {'feature_sets': v[0], 'seeds': v[1]} for k, v in C.RUN_PLAN.items()}
    (C.RESULTS_DIR / 'config.json').write_text(json.dumps(cfg, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', required=True)
    ap.add_argument('--tickers', default=','.join(C.TICKERS))
    ap.add_argument('--seeds', default=None)
    ap.add_argument('--feature-sets', default=None)
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args()
    run(a.models.split(','), a.tickers.split(','),
        [int(s) for s in a.seeds.split(',')] if a.seeds else None,
        a.feature_sets.split(',') if a.feature_sets else None, a.overwrite)


if __name__ == '__main__':
    main()
