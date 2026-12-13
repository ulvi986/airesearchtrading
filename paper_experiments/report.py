"""Step 9: every paper table and figure, built only from saved files.

    python -m paper_experiments.report

Tables T1-T8 -> results/paper/tables/ (CSV + LaTeX)
Figures F1-F7 -> results/paper/figures/ (600 dpi PNG + TIFF, 8 / 12 / 17 cm wide)
Missing inputs (e.g. benchmark not run yet) are skipped with a message.
"""
import json

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C

CM = 1 / 2.54
DPI = 600
MAIN = [('zero', '-'), ('hist_mean', '-'), ('arima', '-'), ('rf_cpu', 'A'), ('rf_cpu', 'B'), ('rf_gpu', 'A'),
        ('rf_gpu', 'B'), ('xgb', 'A'), ('xgb', 'B'), ('lstm', 'B'), ('transformer', 'B'), ('timesfm', '-')]


def label(model, fs):
    name = C.MODEL_NAMES.get(model, model)
    return f'{name} [{fs}]' if fs in ('A', 'B') else name


def save_table(df, name, caption, float_fmt='%.4f'):
    C.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TABLES_DIR / f'{name}.csv', index=False)
    tex = df.to_latex(index=False, float_format=lambda x: float_fmt % x, caption=caption, label=f'tab:{name}',
                      escape=True)
    (C.TABLES_DIR / f'{name}.tex').write_text(tex, encoding='utf-8')
    print(f'table  {name}')


def save_fig(fig, name):
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'tiff'):
        kw = {'pil_kwargs': {'compression': 'tiff_lzw'}} if ext == 'tiff' else {}
        fig.savefig(C.FIGURES_DIR / f'{name}.{ext}', dpi=DPI, bbox_inches='tight', **kw)
    plt.close(fig)
    print(f'figure {name}')


def order(df):
    key = {m: i for i, m in enumerate(MAIN)}
    df = df.copy()
    df['_o'] = [key.get((m, f), 99) for m, f in zip(df['model'], df['feature_set'])]
    return df.sort_values('_o').drop(columns='_o')


def pm(mean, sd, fmt):
    return fmt.format(mean) if pd.isna(sd) else (fmt + ' ± ' + fmt).format(mean, sd)


# ------------------------------------------------------------------ tables
def t1():
    from .data import dataset_summary, load_metadata, load_prices
    df = dataset_summary(load_prices())
    meta = load_metadata()
    save_table(df, 'T1_dataset_summary', f'Dataset summary (Yahoo Finance via yfinance {meta["yfinance_version"]}, '
                                         f'adjusted daily prices {C.START} to {C.END_INCLUSIVE}).', '%.3f')


def t2():
    rows = []
    for k, v in C.MODEL_SETTINGS.items():
        fs, seeds = C.RUN_PLAN[k]
        rows.append({'Model': C.MODEL_NAMES[k], 'Feature sets': ', '.join(fs), 'Seeds': ', '.join(map(str, seeds)),
                     'Settings': '; '.join(f'{a}={b}' for a, b in v.items()) or '-'})
    save_table(pd.DataFrame(rows), 'T2_model_settings', 'Model settings (fixed, not tuned).')


def t3():
    p = C.RESULTS_DIR / 'environment.json'
    if not p.exists():
        print('skip T3 (environment.json missing)')
        return
    e = json.loads(p.read_text())
    rows = [{'Item': k, 'Value': v} for k, v in e.items() if k != 'packages']
    rows += [{'Item': k, 'Value': v} for k, v in e.get('packages', {}).items()]
    save_table(pd.DataFrame(rows), 'T3_hardware_software', 'Hardware and software.')


def accuracy_table(which, name, caption):
    p = C.TABLES_DIR / f'metrics_summary_{which}.csv'
    if not p.exists():
        print(f'skip {name} ({p.name} missing)')
        return None
    s = order(pd.read_csv(p, keep_default_na=False, na_values=['']))
    out = pd.DataFrame({
        'Model': [label(m, f) for m, f in zip(s['model'], s['feature_set'])],
        'Seeds': s['n_seeds'].astype(int),
        'MAE (%)': [pm(a * 100, b * 100, '{:.4f}') for a, b in zip(s['MAE'], s['MAE_sd'])],
        'RMSE (%)': [pm(a * 100, b * 100, '{:.4f}') for a, b in zip(s['RMSE'], s['RMSE_sd'])],
        'MSE ratio': [pm(a, b, '{:.4f}') for a, b in zip(s['MSE_ratio'], s['MSE_ratio_sd'])],
        'DA (%)': ['-' if pd.isna(a) else pm(a * 100, b * 100, '{:.2f}') for a, b in zip(s['DA'], s['DA_sd'])],
        'Majority DA (%)': [f'{a * 100:.2f}' for a in s['Majority_DA']],
    })
    save_table(out, name, caption)
    return s


def t6():
    parts = []
    for w in ['full', 'foundation']:
        p = C.TABLES_DIR / f'dm_vs_zero_counts_{w}.csv'
        if p.exists():
            d = order(pd.read_csv(p, keep_default_na=False, na_values=['']))
            parts.append(pd.DataFrame({'Window': w, 'Model': [label(m, f) for m, f in zip(d['model'], d['feature_set'])],
                                       'Significantly better than zero return': d['better'],
                                       'Significantly worse': d['worse'], 'Tickers': d['tickers']}))
    if parts:
        save_table(pd.concat(parts, ignore_index=True), 'T6a_dm_vs_zero',
                   'Diebold-Mariano tests (squared error, HLN correction, 5% level) against the zero-return forecast: '
                   'number of tickers out of 10.')
    pp = C.TABLES_DIR / 'dm_pairwise_counts_full.csv'
    if pp.exists():
        d = pd.read_csv(pp, keep_default_na=False, na_values=[''])
        out = pd.DataFrame({'Model 1': [label(m, f) for m, f in zip(d['model_1'], d['fs_1'])],
                            'Model 2': [label(m, f) for m, f in zip(d['model_2'], d['fs_2'])],
                            'Model 1 significantly better': d['1_better'], 'Model 2 significantly better': d['2_better']})
        save_table(out, 'T6b_dm_pairwise', 'Pairwise Diebold-Mariano tests, full test period: number of tickers out of 10.')


def t7():
    p = C.TABLES_DIR / 'backtest_portfolio_full.csv'
    if not p.exists():
        print('skip T7 (backtest not run)')
        return
    d = pd.read_csv(p, keep_default_na=False, na_values=[''])
    d = pd.concat([order(d[d['model'] != 'buy_and_hold']), d[d['model'] == 'buy_and_hold']])
    out = pd.DataFrame({'Model': [('Buy and hold' if m == 'buy_and_hold' else label(m, f))
                                  for m, f in zip(d['model'], d['feature_set'])],
                        'Cost (bps)': d['cost_bps'], 'Ann. return (%)': d['ann_return'] * 100,
                        'Ann. volatility (%)': d['ann_vol'] * 100, 'Sharpe': d['sharpe'],
                        'Max drawdown (%)': d['max_drawdown'] * 100, 'Turnover / year': d['turnover_per_year'],
                        'Avg exposure': d['avg_exposure']})
    out = out.sort_values(['Cost (bps)'], kind='stable')
    save_table(out, 'T7_backtest', 'Long/flat backtest, equal-weight portfolio of the 10 tickers, full test period '
                                   '(signal = mean prediction over seeds).', '%.2f')


def speed_summary():
    p = C.RESULTS_DIR / 'timing.csv'
    if not p.exists():
        return None
    t = pd.read_csv(p)
    t = t[t['test'] == 'speed']
    if t.empty:
        return None
    med = t.groupby(['model', 'device', 'stage'])['seconds'].median().unstack('device')
    return med.reset_index()


def t8():
    med = speed_summary()
    if med is None:
        print('skip T8 (speed benchmark not run)')
        return
    med['Speed-up (CPU / GPU)'] = med['cpu'] / med['cuda'] if 'cuda' in med else np.nan
    out = med.rename(columns={'model': 'Model', 'stage': 'Stage', 'cpu': 'CPU (s)', 'cuda': 'GPU (s)'})
    save_table(out, 'T8_cpu_vs_gpu', 'CPU vs GPU time (median of 3 runs after one warm-up). Trees and deep models: '
                                     'largest walk-forward training window of all 10 tickers (deep models: 3 epochs); '
                                     'TimesFM: inference on every AMZN test day.', '%.3f')


# ------------------------------------------------------------------ figures
def f1():
    fig, (a, b) = plt.subplots(2, 1, figsize=(17 * CM, 9 * CM), gridspec_kw={'height_ratios': [1, 1.1]})
    steps = ['Frozen snapshot\n10 stocks,\nS&P 500, VIX\n2013-2026', 'Features\n(close of day t)\nset A / set B\n128-day windows',
             'Walk-forward\nretrain every\n63 days,\nexpanding window', 'Models\nbaselines, ARIMA\nRF, XGBoost\nLSTM, Transformer\nTimesFM',
             'Evaluation\nMSE ratio, DA\nDM tests\nbacktest, timing']
    a.set_xlim(0, len(steps))
    a.set_ylim(0, 1)
    a.axis('off')
    for i, s in enumerate(steps):
        a.add_patch(plt.Rectangle((i + 0.05, 0.12), 0.85, 0.76, fc='#e8eef7', ec='#3b5b92', lw=0.8))
        a.text(i + 0.475, 0.5, s, ha='center', va='center', fontsize=5.5)
        if i < len(steps) - 1:
            a.annotate('', xy=(i + 1.05, 0.5), xytext=(i + 0.9, 0.5), arrowprops=dict(arrowstyle='->', lw=0.8))
    from .data import aligned_frames, load_prices
    from .features import build_all
    from .splits import walk_forward_blocks
    td = build_all(aligned_frames(load_prices()))['AMZN']
    blocks = walk_forward_blocks(len(td.y))
    show = [0, 1, 2, len(blocks) - 1]
    for row, k in enumerate(show):
        bl = blocks[k]
        d = td.dates
        y = len(show) - row
        b.barh(y, (d[bl.fit_end - 1] - d[0]).days, left=0, color='#3b5b92', height=0.6)
        b.barh(y, (d[bl.train_end - 1] - d[bl.fit_end]).days, left=(d[bl.fit_end] - d[0]).days, color='#9fb6dd', height=0.6)
        b.barh(y, (d[bl.test_end - 1] - d[bl.test_start]).days + 1, left=(d[bl.test_start] - d[0]).days, color='#d9534f', height=0.6)
        b.text(-60, y, f'block {bl.number + 1}', ha='right', va='center', fontsize=6)
    b.text(-60, 1.6, '...', ha='right', fontsize=8)
    ticks = pd.date_range(td.dates[0], td.dates[-1], freq='2YS')
    b.set_xticks([(t - td.dates[0]).days for t in ticks])
    b.set_xticklabels([t.year for t in ticks], fontsize=6)
    b.set_yticks([])
    b.set_xlim(-600, (td.dates[-1] - td.dates[0]).days + 30)
    from matplotlib.patches import Patch
    b.legend(handles=[Patch(color='#3b5b92', label='training'), Patch(color='#9fb6dd', label='validation (126 days, early stopping)'),
                      Patch(color='#d9534f', label='test block (63 days)')], fontsize=6, loc='upper center',
             bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    b.set_title(f'{len(blocks)} walk-forward blocks, test days {td.dates[blocks[0].test_start].date()} to {td.dates[-1].date()}', fontsize=7)
    save_fig(fig, 'F1_pipeline_walkforward')


def f2():
    from sklearn.ensemble import RandomForestRegressor
    from .data import load_prices
    p = load_prices()
    g = p[p['ticker'] == 'AMZN'].sort_values('date')
    X = g[['open', 'high', 'low', 'close', 'volume']].to_numpy()[:-1]
    y = g['close'].to_numpy()[1:]
    dates = g['date'].to_numpy()[1:]
    split = int(len(X) * 0.8)
    m = RandomForestRegressor(n_estimators=100, max_features='sqrt', random_state=0, n_jobs=-1).fit(X[:split - 1], y[:split - 1])
    pred = m.predict(X[split:])
    fig, ax = plt.subplots(figsize=(12 * CM, 6 * CM))
    ax.plot(dates[split:], y[split:], lw=0.8, label='actual close')
    ax.plot(dates[split:], pred, lw=0.8, label='Random Forest prediction (price target)')
    ax.axhline(y[:split - 1].max(), color='grey', ls='--', lw=0.7, label='training maximum')
    ax.set_ylabel('AMZN close (USD)', fontsize=7)
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=6, frameon=False)
    save_fig(fig, 'F2_rf_price_level_cap')


def f3():
    p = C.TABLES_DIR / 'metrics_per_ticker_full.csv'
    if not p.exists():
        print('skip F3')
        return
    d = pd.read_csv(p, keep_default_na=False, na_values=[''])
    d = d.groupby(['model', 'feature_set', 'ticker'])[['DA', 'Majority_DA']].mean().reset_index()
    models = [(m, f) for m, f in MAIN if m != 'zero' and ((d['model'] == m) & (d['feature_set'] == f)).any()]
    fig, ax = plt.subplots(figsize=(17 * CM, 8 * CM))
    x = np.arange(len(C.TICKERS))
    width = 0.8 / len(models)
    cmap = plt.get_cmap('tab20')
    for i, (m, f) in enumerate(models):
        g = d[(d['model'] == m) & (d['feature_set'] == f)].set_index('ticker').reindex(C.TICKERS)
        ax.scatter(x - 0.4 + width * (i + 0.5), g['DA'] * 100, s=6, color=cmap(i), label=label(m, f), zorder=3)
    maj = d.groupby('ticker')['Majority_DA'].first().reindex(C.TICKERS) * 100
    ax.scatter(x, maj, marker='_', s=300, color='black', lw=1.2, label='majority DA', zorder=4)
    ax.axhline(50, color='grey', lw=0.5, ls=':')
    ax.set_xticks(x)
    ax.set_xticklabels(C.TICKERS, fontsize=6)
    ax.set_ylabel('Directional accuracy (%)', fontsize=7)
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=5, ncol=4, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.1))
    save_fig(fig, 'F3_da_per_ticker')


def f4():
    from .results import load_predictions
    df = load_predictions()
    picks = [(m, f) for m, f in [('xgb', 'B'), ('lstm', 'B'), ('transformer', 'B'), ('timesfm', '-')]
             if ((df['model'] == m) & (df['feature_set'] == f)).any()]
    if not picks:
        print('skip F4')
        return
    fig, axes = plt.subplots(1, len(picks), figsize=(17 * CM, 4.6 * CM), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (m, f) in zip(axes, picks):
        g = df[(df['model'] == m) & (df['feature_set'] == f) & (df['ticker'] == 'AMZN') & (df['seed'] == 0)]
        ax.scatter(g['y_true'] * 100, g['y_pred'] * 100, s=1.5, alpha=0.4)
        ax.axhline(0, color='grey', lw=0.4)
        ax.axvline(0, color='grey', lw=0.4)
        ax.plot([-10, 10], [-10, 10], color='red', lw=0.5, ls='--')
        ax.set_xlim(-10, 10)
        ax.set_ylim(-10, 10)
        ax.set_title(label(m, f), fontsize=6)
        ax.tick_params(labelsize=5)
        ax.set_xlabel('actual return (%)', fontsize=6)
    axes[0].set_ylabel('predicted return (%)', fontsize=6)
    save_fig(fig, 'F4_pred_vs_actual_AMZN')


def f5():
    p = C.TABLES_DIR / 'backtest_equity_10bps_full.csv'
    if not p.exists():
        print('skip F5')
        return
    e = pd.read_csv(p, index_col=0, parse_dates=True)
    fig, ax = plt.subplots(figsize=(17 * CM, 7 * CM))
    for col in e.columns:
        m, f = col.split('|')
        if m == 'buy_and_hold':
            ax.plot(e.index, e[col], color='black', lw=1.2, label='Buy and hold')
        elif (m, f) in MAIN:
            ax.plot(e.index, e[col], lw=0.7, label=label(m, f))
    ax.set_yscale('log')
    ax.set_ylabel('growth of 1 (log scale)', fontsize=7)
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=5, ncol=3, frameon=False)
    save_fig(fig, 'F5_backtest_10bps')


def f6():
    med = speed_summary()
    if med is None or 'cuda' not in med:
        print('skip F6')
        return
    fit = med[med['stage'].str.startswith('fit') & med['cuda'].notna() & med['cpu'].notna()].copy()
    pred = med[(med['model'].str.startswith('TimesFM')) & med['cuda'].notna()].copy()
    d = pd.concat([fit, pred])
    d['speedup'] = d['cpu'] / d['cuda']
    fig, ax = plt.subplots(figsize=(12 * CM, 6 * CM))
    names = [f'{m}\n({s})' for m, s in zip(d['model'], d['stage'])]
    ax.barh(names, d['speedup'], color=['#3b5b92' if v >= 1 else '#d9534f' for v in d['speedup']])
    ax.axvline(1, color='black', lw=0.7)
    ax.set_xscale('log')
    ax.set_xlabel('GPU speed-up (CPU time / GPU time, log scale)', fontsize=7)
    ax.tick_params(labelsize=6)
    save_fig(fig, 'F6_gpu_speedup')


def f7():
    p = C.RESULTS_DIR / 'timing.csv'
    if not p.exists():
        print('skip F7')
        return
    t = pd.read_csv(p)
    t = t[(t['test'] == 'scaling') & t['stage'].str.startswith('fit')]
    if t.empty:
        print('skip F7')
        return
    med = t.groupby(['model', 'device', 'n_tickers'])['seconds'].median().reset_index()
    fig, ax = plt.subplots(figsize=(12 * CM, 7 * CM))
    for (m, dev), g in med.groupby(['model', 'device']):
        ax.plot(g['n_tickers'], g['seconds'], marker='o', ms=3, lw=0.9, ls='-' if dev == 'cuda' else '--',
                label=f'{m} ({"GPU" if dev == "cuda" else "CPU"})')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('number of tickers in the pooled training set', fontsize=7)
    ax.set_ylabel('training time (s)', fontsize=7)
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=5, frameon=False)
    save_fig(fig, 'F7_scaling')


def main():
    from .backtest import run_backtest
    from .evaluate import evaluate_all
    from .results import load_predictions, merge_parts
    merge_parts()
    df = load_predictions()
    evaluate_all(df)
    run_backtest(df)
    t1(); t2(); t3()
    accuracy_table('full', 'T4_accuracy_full', 'Accuracy on all walk-forward test days (mean ± sd over seeds, averaged '
                                               'over 10 tickers). MAE and RMSE of daily log returns in %.')
    accuracy_table('foundation', 'T5_accuracy_foundation',
                   f'Accuracy on the foundation window (test days from {C.FOUNDATION_WINDOW_START}, after the TimesFM 2.5 release).')
    t6(); t7(); t8()
    f1(); f2(); f3(); f4(); f5(); f6(); f7()


if __name__ == '__main__':
    main()
