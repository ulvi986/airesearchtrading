"""Section 3 metrics per ticker / model / feature set / seed, and Diebold-Mariano tests.

    python -m paper_experiments.evaluate          # writes results/paper/tables/*metrics*.csv and DM tables
"""
import numpy as np
import pandas as pd

from . import config as C
from . import metrics as M

KEYS = ['model', 'feature_set', 'seed']


def window(df, which):
    if which == 'full':
        return df
    if which == 'foundation':
        return df[df['date'] >= pd.Timestamp(C.FOUNDATION_WINDOW_START)]
    raise ValueError(which)


def per_ticker_metrics(df):
    rows = []
    for (model, fs, seed, t), g in df.groupby(KEYS + ['ticker'], sort=False):
        y, p = g['y_true'].to_numpy(), g['y_pred'].to_numpy()
        rows.append({'model': model, 'feature_set': fs, 'seed': seed, 'ticker': t, 'n_days': len(g),
                     'MAE': M.mae(y, p), 'RMSE': M.rmse(y, p), 'MSE_ratio': M.mse_ratio(y, p),
                     'DA': M.directional_accuracy(y, p), 'Majority_DA': M.majority_da(y), 'Up_share': M.up_share(y),
                     'No_call_share': M.no_call_share(y, p)})
    return pd.DataFrame(rows)


def summary_table(per_ticker):
    """Average over tickers per seed, then mean and sd over seeds."""
    by_seed = per_ticker.groupby(KEYS)[['MAE', 'RMSE', 'MSE_ratio', 'DA', 'Majority_DA']].mean().reset_index()
    agg = by_seed.groupby(['model', 'feature_set']).agg(['mean', 'std', 'count'])
    out = pd.DataFrame(index=agg.index)
    for m in ['MAE', 'RMSE', 'MSE_ratio', 'DA', 'Majority_DA']:
        out[m] = agg[(m, 'mean')]
        out[m + '_sd'] = agg[(m, 'std')]
    out['n_seeds'] = agg[('MAE', 'count')]
    return out.reset_index()


def seed_averaged(df):
    """One prediction per day: mean over seeds (used for DM tests and the backtest)."""
    return df.groupby(['model', 'feature_set', 'ticker', 'date'], sort=False).agg(
        y_true=('y_true', 'first'), y_pred=('y_pred', 'mean')).reset_index()


def dm_vs_zero(avg, alpha=0.05):
    zero = avg[avg['model'] == 'zero'].set_index(['ticker', 'date'])['y_true']
    rows = []
    for (model, fs), g in avg.groupby(['model', 'feature_set'], sort=False):
        if model == 'zero':
            continue
        better = worse = 0
        for t, gt in g.groupby('ticker'):
            gt = gt.set_index('date')
            y = gt['y_true'].to_numpy()
            stat, p = M.dm_test(y - gt['y_pred'].to_numpy(), y)  # model error vs zero-return error (= y)
            rows_t = {'model': model, 'feature_set': fs, 'ticker': t, 'DM': stat, 'p': p}
            rows.append(rows_t)
    res = pd.DataFrame(rows)
    res['better'] = (res['DM'] < 0) & (res['p'] < alpha)
    res['worse'] = (res['DM'] > 0) & (res['p'] < alpha)
    count = res.groupby(['model', 'feature_set'])[['better', 'worse']].sum().reset_index()
    count['tickers'] = res.groupby(['model', 'feature_set'])['ticker'].count().values
    return res, count


def dm_pairwise(avg, pairs, alpha=0.05):
    rows = []
    idx = avg.set_index(['model', 'feature_set', 'ticker', 'date'])
    for (m1, f1), (m2, f2) in pairs:
        for t in C.TICKERS:
            try:
                a = idx.loc[(m1, f1, t)]
                b = idx.loc[(m2, f2, t)]
            except KeyError:
                continue
            j = a.join(b, lsuffix='_1', rsuffix='_2', how='inner')
            y = j['y_true_1'].to_numpy()
            stat, p = M.dm_test(y - j['y_pred_1'].to_numpy(), y - j['y_pred_2'].to_numpy())
            rows.append({'model_1': m1, 'fs_1': f1, 'model_2': m2, 'fs_2': f2, 'ticker': t, 'DM': stat, 'p': p})
    res = pd.DataFrame(rows)
    if res.empty:
        return res, res
    res['1_better'] = (res['DM'] < 0) & (res['p'] < alpha)
    res['2_better'] = (res['DM'] > 0) & (res['p'] < alpha)
    count = res.groupby(['model_1', 'fs_1', 'model_2', 'fs_2'])[['1_better', '2_better']].sum().reset_index()
    return res, count


def evaluate_all(df):
    C.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for w in ['full', 'foundation']:
        d = window(df, w)
        pt = per_ticker_metrics(d)
        pt.to_csv(C.TABLES_DIR / f'metrics_per_ticker_{w}.csv', index=False)
        st = summary_table(pt)
        st.to_csv(C.TABLES_DIR / f'metrics_summary_{w}.csv', index=False)
        avg = seed_averaged(d)
        dm_t, dm_c = dm_vs_zero(avg)
        dm_t.to_csv(C.TABLES_DIR / f'dm_vs_zero_per_ticker_{w}.csv', index=False)
        dm_c.to_csv(C.TABLES_DIR / f'dm_vs_zero_counts_{w}.csv', index=False)
        main = [(m, f) for m, f in [('arima', '-'), ('rf_cpu', 'B'), ('rf_gpu', 'B'), ('xgb', 'B'), ('lstm', 'B'),
                                    ('transformer', 'B'), ('timesfm', '-')] if ((avg['model'] == m) & (avg['feature_set'] == f)).any()]
        pairs = [(main[i], main[j]) for i in range(len(main)) for j in range(i + 1, len(main))]
        dp_t, dp_c = dm_pairwise(avg, pairs)
        dp_t.to_csv(C.TABLES_DIR / f'dm_pairwise_per_ticker_{w}.csv', index=False)
        dp_c.to_csv(C.TABLES_DIR / f'dm_pairwise_counts_{w}.csv', index=False)
        out[w] = dict(per_ticker=pt, summary=st, dm_counts=dm_c, dm_pairwise=dp_c)
    return out


if __name__ == '__main__':
    from .results import load_predictions, merge_parts
    merge_parts()
    res = evaluate_all(load_predictions())
    pd.set_option('display.width', 200)
    print(res['full']['summary'].round(4).to_string())
    print(res['full']['dm_counts'].to_string())
