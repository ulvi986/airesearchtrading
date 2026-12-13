"""Step 8: CPU vs GPU speed benchmark and scaling test. Run when the GPU is otherwise idle.

    python -m paper_experiments.benchmark speed      # same data and settings on both devices
    python -m paper_experiments.benchmark scaling    # pooled model on N = 10..500 S&P 500 tickers
    python -m paper_experiments.benchmark env        # environment.json only

Rules: one warm-up run (not counted), median of 3 timed runs, fit and predict timed separately,
torch.cuda.synchronize() before GPU timers stop, CPU uses all 28 threads.
"""
import argparse
import json
import os
import platform
import statistics
import subprocess
import time

import numpy as np
import pandas as pd
import torch

from . import config as C
from .data import aligned_frames, load_prices
from .features import TickerData, build_all
from .models.deep import predict_net, train_net
from .models.trees import make_rf_cpu, make_rf_gpu, make_xgb
from .scaling import Standardizer
from .splits import walk_forward_blocks

CPU_THREADS = os.cpu_count() or 28
REPEATS = 3


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def clock():
    sync()
    return time.perf_counter()


# ------------------------------------------------------------------ environment
def environment():
    import sklearn
    import statsforecast
    import xgboost
    info = {'python': platform.python_version(), 'os': platform.platform(), 'cpu': platform.processor(),
            'cpu_threads': CPU_THREADS}
    try:
        out = subprocess.run(['powershell', '-NoProfile', '-Command',
                              '(Get-CimInstance Win32_Processor).Name; [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)'],
                             capture_output=True, text=True, timeout=60).stdout.split('\n')
        info['cpu'] = out[0].strip()
        info['ram_gb'] = float(out[1].strip())
    except Exception:
        pass
    if torch.cuda.is_available():
        info['gpu'] = torch.cuda.get_device_name(0)
        info['gpu_memory_gb'] = round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 1)
        info['cuda_runtime'] = torch.version.cuda
        try:
            q = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                               capture_output=True, text=True, timeout=60).stdout.strip()
            info['nvidia_driver'] = q
        except Exception:
            pass
    pk = {'torch': torch.__version__, 'xgboost': xgboost.__version__, 'scikit-learn': sklearn.__version__,
          'pandas': pd.__version__, 'numpy': np.__version__, 'statsforecast': statsforecast.__version__}
    for name in ['timesfm', 'yfinance', 'matplotlib', 'scipy', 'pyarrow']:
        try:
            from importlib.metadata import version
            pk[name] = version(name)
        except Exception:
            pass
    info['packages'] = pk
    try:
        info['git_commit'] = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=C.REPO, capture_output=True,
                                            text=True).stdout.strip()
    except Exception:
        pass
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (C.RESULTS_DIR / 'environment.json').write_text(json.dumps(info, indent=1))
    return info


# ------------------------------------------------------------------ helpers
def tree_job(kind, device, seed=0, xgb_rounds=2000):
    def fit(X, y):
        if kind == 'rf_xgb':
            m = make_rf_gpu(X.shape[1], seed, device=device)
        elif kind == 'rf_sklearn':
            m = make_rf_cpu(seed)
        else:
            m = make_xgb(seed, device=device, early_stopping=False, n_estimators=xgb_rounds)
        return m.fit(X, y)
    return fit


def time_trees(label, device, fit_fn, datasets, n_tickers, n_rows, rows):
    """datasets: list of (X_train, y_train, X_test). Warm-up on the first dataset, then 3 timed runs."""
    fit_fn(datasets[0][0], datasets[0][1]).predict(datasets[0][2])
    for rep in range(REPEATS):
        tf = tp = 0.0
        for X, y, Xt in datasets:
            t0 = clock()
            m = fit_fn(X, y)
            t1 = clock()
            m.predict(Xt)
            t2 = clock()
            tf, tp = tf + t1 - t0, tp + t2 - t1
        rows += [dict(model=label, device=device, n_tickers=n_tickers, n_rows=n_rows, stage='fit', seconds=tf, repeat=rep),
                 dict(model=label, device=device, n_tickers=n_tickers, n_rows=n_rows, stage='predict', seconds=tp, repeat=rep)]
        print(f'{label:22s} {device:4s} N={n_tickers:3d} rep {rep}: fit {tf:8.2f}s predict {tp:6.3f}s', flush=True)


def deep_once(kind, device, seq, pos_fit, y_fit, pos_test, epochs, seed=0):
    t0 = clock()
    net, seq_t, _ = train_net(kind, seq, pos_fit, y_fit, np.array([], int), np.array([]), seed, torch.device(device),
                              max_epochs=epochs, patience=10 ** 9)
    t1 = clock()
    predict_net(net, seq_t, pos_test)
    t2 = clock()
    del net, seq_t
    if device == 'cuda':
        torch.cuda.empty_cache()
    return t1 - t0, t2 - t1


def time_deep(kind, device, jobs, epochs, n_tickers, n_rows, rows, repeats=REPEATS):
    """jobs: list of (seq, pos_fit, y_fit, pos_test). Warm-up: one epoch on a small slice of the first job."""
    s, pf, yf, pt = jobs[0]
    deep_once(kind, device, s, pf[:512], yf[:512], pt[:64], 1)
    for rep in range(repeats):
        tf = tp = 0.0
        for s, pf, yf, pt in jobs:
            a, b = deep_once(kind, device, s, pf, yf, pt, epochs)
            tf, tp = tf + a, tp + b
        rows += [dict(model=kind, device=device, n_tickers=n_tickers, n_rows=n_rows, stage=f'fit_{epochs}ep', seconds=tf, repeat=rep),
                 dict(model=kind, device=device, n_tickers=n_tickers, n_rows=n_rows, stage='predict', seconds=tp, repeat=rep)]
        print(f'{kind:22s} {device:4s} N={n_tickers:3d} rep {rep}: fit {tf:8.2f}s predict {tp:6.3f}s', flush=True)


# ------------------------------------------------------------------ speed benchmark
DEEP_BENCH_EPOCHS = 3


def speed():
    torch.set_num_threads(CPU_THREADS)
    data = build_all(aligned_frames(load_prices()))
    tds = [data[t] for t in C.TICKERS]
    last = walk_forward_blocks(len(tds[0].y))[-1]  # largest training window
    datasets = [(td.XB[last.train], td.y[last.train], td.XB[last.test]) for td in tds]
    n_rows = sum(len(d[1]) for d in datasets)
    rows = []
    for label, kind, devices in [('Random Forest (XGBoost RF mode)', 'rf_xgb', ['cuda', 'cpu']),
                                 ('Random Forest Regressor (sklearn)', 'rf_sklearn', ['cpu']),
                                 ('XGBoost (2000 rounds)', 'xgb', ['cuda', 'cpu'])]:
        for dev in devices:
            time_trees(label, dev, tree_job(kind, dev), datasets, len(tds), n_rows, rows)
    jobs = []
    for td in tds:
        cols = td.seq_cols('B')
        sc = Standardizer().fit(td.seq_values[: td.pos[last.train_end - 1] + 1][:, cols])
        seq = np.nan_to_num(sc.transform(td.seq_values[:, cols]))
        y = td.y[last.train]
        jobs.append((seq, td.pos[last.train], (y - y.mean()) / y.std(), td.pos[last.test]))
    for kind in ['lstm', 'transformer']:
        for dev in ['cuda', 'cpu']:
            time_deep(kind, dev, jobs, DEEP_BENCH_EPOCHS, len(tds), n_rows, rows)
    # TimesFM inference: AMZN, every walk-forward test day
    from .models.timesfm_model import contexts, load_timesfm
    amzn = data['AMZN']
    blocks = walk_forward_blocks(len(amzn.y))
    inputs = contexts(amzn, range(blocks[0].test_start, blocks[-1].test_end))
    for dev in ['cuda', 'cpu']:
        m, _ = load_timesfm(dev)
        m.forecast(horizon=1, inputs=inputs[:256])
        for rep in range(REPEATS):
            t0 = clock()
            m.forecast(horizon=1, inputs=inputs)
            t1 = clock()
            rows.append(dict(model='TimesFM 2.5 (inference)', device=dev, n_tickers=1, n_rows=len(inputs), stage='predict',
                             seconds=t1 - t0, repeat=rep))
            print(f'TimesFM {dev} rep {rep}: {t1 - t0:.2f}s for {len(inputs)} forecasts', flush=True)
    out = pd.DataFrame(rows)
    out.insert(0, 'test', 'speed')
    save_timing(out, 'speed')
    return out


# ------------------------------------------------------------------ scaling test
SCALING_N = [10, 50, 100, 250, 500]
SCALING_XGB_ROUNDS = 500
SCALING_DEEP_EPOCHS = 1


def pooled_data(n):
    sp = load_prices(C.SP500_SNAPSHOT_DIR)
    main = load_prices()
    prices = pd.concat([sp, main[main['ticker'].isin([C.MARKET, C.VIX])]], ignore_index=True)
    meta = json.loads((C.SP500_SNAPSHOT_DIR / 'metadata.json').read_text())
    order = list(dict.fromkeys(C.TICKERS + meta['tickers']))
    order = [t for t in order if t not in (C.MARKET, C.VIX)][:n]
    frames = aligned_frames(prices, order)
    tds = [TickerData(t, f) for t, f in frames.items()]
    tds = [td for td in tds if len(td.y) > 300]
    X = np.vstack([td.XB for td in tds])
    y = np.concatenate([td.y for td in tds])
    # pooled sequences: concatenate calendars, shift positions
    seqs, pos, off = [], [], 0
    for td in tds:
        cols = td.seq_cols('B')
        seqs.append(td.seq_values[:, cols])
        pos.append(td.pos + off)
        off += len(td.seq_values)
    seq = np.vstack(seqs)
    seq = np.nan_to_num(Standardizer().fit(seq).transform(seq))
    return len(tds), X, y, seq, np.concatenate(pos)


def scaling(ns=SCALING_N):
    torch.set_num_threads(CPU_THREADS)
    rows = []
    for n in ns:
        n_used, X, y, seq, pos = pooled_data(n)
        ys = (y - y.mean()) / y.std()
        n_test = min(5000, len(y))
        ds = [(X, y, X[-n_test:])]
        print(f'--- N={n} ({n_used} tickers with data), rows={len(y)}', flush=True)
        for label, kind, devices in [('Random Forest (XGBoost RF mode)', 'rf_xgb', ['cuda', 'cpu']),
                                     ('Random Forest Regressor (sklearn)', 'rf_sklearn', ['cpu']),
                                     (f'XGBoost ({SCALING_XGB_ROUNDS} rounds)', 'xgb', ['cuda', 'cpu'])]:
            for dev in devices:
                time_trees(label, dev, tree_job(kind, dev, xgb_rounds=SCALING_XGB_ROUNDS), ds, n_used, len(y), rows)
        for dev in ['cuda', 'cpu']:
            reps = REPEATS if (dev == 'cuda' or n <= 100) else 1
            time_deep('lstm', dev, [(seq, pos, ys, pos[-n_test:])], SCALING_DEEP_EPOCHS, n_used, len(y), rows, reps)
        out = pd.DataFrame(rows)
        out.insert(0, 'test', 'scaling')
        save_timing(out, 'scaling')  # saved after every N, so a stop loses little
    return out


def save_timing(df, test):
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = C.RESULTS_DIR / 'timing.csv'
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(old):
        old = old[old['test'] != test]
    pd.concat([old, df], ignore_index=True).to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['speed', 'scaling', 'env'])
    ap.add_argument('--n', default=None, help='comma list of N for scaling')
    a = ap.parse_args()
    environment()
    if a.what == 'speed':
        speed()
    elif a.what == 'scaling':
        scaling([int(x) for x in a.n.split(',')] if a.n else SCALING_N)


if __name__ == '__main__':
    main()
