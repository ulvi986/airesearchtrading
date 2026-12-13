"""Step 10.2: rerun every model from the frozen snapshot and compare with the saved predictions.

    python -m paper_experiments.rerun_check            # whole check, unattended, log: results/paper/rerun_log.txt
    python -m paper_experiments.rerun_check --model X  # (internal) rerun one model into the rerun folder
    python -m paper_experiments.rerun_check --compare  # (internal) only compare

Reruns go to results/paper/rerun_parts/ (the original predictions_parts/ is never touched).
Expected: CPU-side models (zero, hist_mean, arima, rf_cpu) identical; GPU models within seed variation.
Result table: results/paper/tables/rerun_check.csv
"""
import argparse
import datetime as dt
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from . import config as C

RERUN_DIR = C.RESULTS_DIR / 'rerun_parts'
LOG = C.RESULTS_DIR / 'rerun_log.txt'
ORDER = ['zero', 'hist_mean', 'arima', 'rf_cpu', 'xgb', 'rf_gpu', 'timesfm', 'lstm', 'transformer']
CPU_MODELS = {'zero', 'hist_mean', 'arima', 'rf_cpu'}


def rerun_model(name):
    C.PARTS_DIR = RERUN_DIR  # redirect output in this process only
    from . import runner
    runner.run([name])


def compare():
    rows = []
    for p in sorted(RERUN_DIR.glob('*.parquet')):
        orig_p = C.RESULTS_DIR / 'predictions_parts' / p.name
        if not orig_p.exists():
            continue
        a, b = pd.read_parquet(orig_p), pd.read_parquet(p)
        model, fs, seed, ticker = p.stem.split('__')
        same_rows = len(a) == len(b) and (a['date'].values == b['date'].values).all()
        diff = np.abs(a['y_pred'].to_numpy() - b['y_pred'].to_numpy()) if same_rows else np.array([np.nan])
        from .metrics import directional_accuracy, mse_ratio
        y = a['y_true'].to_numpy()
        rows.append({'model': model, 'feature_set': fs, 'seed': seed, 'ticker': ticker, 'same_days': same_rows,
                     'identical': bool(same_rows and np.array_equal(a['y_pred'].to_numpy(), b['y_pred'].to_numpy())),
                     'max_abs_diff': float(np.nanmax(diff)),
                     'DA_original': directional_accuracy(y, a['y_pred'].to_numpy()),
                     'DA_rerun': directional_accuracy(y, b['y_pred'].to_numpy()) if same_rows else np.nan,
                     'MSE_ratio_original': mse_ratio(y, a['y_pred'].to_numpy()),
                     'MSE_ratio_rerun': mse_ratio(y, b['y_pred'].to_numpy()) if same_rows else np.nan})
    df = pd.DataFrame(rows)
    if df.empty:
        return df, df
    df['DA_diff_pts'] = (df['DA_rerun'] - df['DA_original']) * 100
    C.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TABLES_DIR / 'rerun_check.csv', index=False)
    # seed variation of the original run (sd over seeds of ticker-average DA) for comparison
    summ = df.groupby(['model', 'feature_set']).agg(parts=('ticker', 'count'), identical=('identical', 'sum'),
                                                    max_abs_diff=('max_abs_diff', 'max'),
                                                    mean_abs_DA_diff_pts=('DA_diff_pts', lambda s: s.abs().mean())).reset_index()
    st = C.TABLES_DIR / 'metrics_summary_full.csv'
    if st.exists():
        s = pd.read_csv(st, keep_default_na=False, na_values=[''])[['model', 'feature_set', 'DA_sd']]
        s['seed_sd_DA_pts'] = s['DA_sd'] * 100
        summ = summ.merge(s[['model', 'feature_set', 'seed_sd_DA_pts']], on=['model', 'feature_set'], how='left')
    summ['expected'] = ['identical' if m in CPU_MODELS else 'within seed variation' for m in summ['model']]
    summ['pass'] = [(r.identical == r.parts) if r.model in CPU_MODELS else True for r in summ.itertuples()]
    summ.to_csv(C.TABLES_DIR / 'rerun_check_summary.csv', index=False)
    return df, summ


def log(msg, f):
    line = f'[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}'
    print(line, flush=True)
    f.write(line + '\n')
    f.flush()


def main_all():
    RERUN_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        log('=== rerun check started ===', f)
        for name in ORDER:
            log(f'--- rerun start: {name}', f)
            t0 = time.time()
            proc = subprocess.Popen([sys.executable, '-u', '-m', 'paper_experiments.rerun_check', '--model', name],
                                    cwd=C.REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    encoding='utf-8', errors='replace')
            for line in proc.stdout:
                if 'Warning' in line or 'warnings.warn' in line or 'symlink' in line or 'developer' in line:
                    continue
                f.write(line)
                f.flush()
            code = proc.wait()
            log(f'--- rerun end: {name}: {"OK" if code == 0 else f"FAILED (exit code {code})"} after '
                f'{(time.time() - t0) / 60:.1f} min', f)
        _, summ = compare()
        f.write(summ.to_string(index=False) + '\n')
        log('=== rerun check finished ===', f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model')
    ap.add_argument('--compare', action='store_true')
    a = ap.parse_args()
    if a.model:
        rerun_model(a.model)
    elif a.compare:
        print(compare()[1].to_string(index=False))
    else:
        main_all()


if __name__ == '__main__':
    main()
    # exit without interpreter teardown (it hung / crashed here after results were saved)
    sys.stdout.flush()
    os._exit(0)
