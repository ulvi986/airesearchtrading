"""Long/flat trading backtest on the walk-forward predictions.

Rule: long if the predicted next-day log return > 0, otherwise flat; the position is taken at the
close of day t and earns the return from close t to close t+1. Costs per one-way trade, charged
only when the position changes. Signal = mean prediction over seeds.
The portfolio is equal-weight across the 10 tickers (daily mean of ticker strategy returns).

    python -m paper_experiments.backtest
"""
import numpy as np
import pandas as pd

from . import config as C
from .evaluate import seed_averaged, window


def strategy_returns(avg, cost_bps):
    out = []
    for (model, fs, t), g in avg.groupby(['model', 'feature_set', 'ticker'], sort=False):
        g = g.sort_values('date')
        pos = (g['y_pred'].to_numpy() > 0).astype(float)
        simple = np.expm1(g['y_true'].to_numpy())
        trades = np.abs(np.diff(np.concatenate([[0.0], pos])))
        r = pos * simple - trades * cost_bps / 1e4
        out.append(pd.DataFrame({'model': model, 'feature_set': fs, 'ticker': t, 'date': g['date'].to_numpy(),
                                 'ret': r, 'pos': pos, 'trade': trades}))
    return pd.concat(out, ignore_index=True)


def buy_and_hold(avg):
    base = avg[avg['model'] == 'zero'][['ticker', 'date', 'y_true']].copy()
    base['ret'] = np.expm1(base['y_true'])
    base['model'], base['feature_set'], base['pos'] = 'buy_and_hold', '-', 1.0
    base['trade'] = 0.0
    first = base.groupby('ticker')['date'].transform('min') == base['date']
    base.loc[first, 'trade'] = 1.0
    return base[['model', 'feature_set', 'ticker', 'date', 'ret', 'pos', 'trade']]


def perf(r, trades=None):
    r = np.asarray(r, float)
    n = len(r)
    eq = np.cumprod(1 + r)
    ann_ret = eq[-1] ** (C.TRADING_DAYS / n) - 1
    ann_vol = r.std(ddof=1) * np.sqrt(C.TRADING_DAYS)
    sharpe = r.mean() / r.std(ddof=1) * np.sqrt(C.TRADING_DAYS) if r.std() > 0 else float('nan')
    mdd = float(np.min(eq / np.maximum.accumulate(eq) - 1))
    out = {'ann_return': ann_ret, 'ann_vol': ann_vol, 'sharpe': sharpe, 'max_drawdown': mdd}
    if trades is not None:
        out['turnover_per_year'] = float(np.sum(trades) / n * C.TRADING_DAYS)
    return out


def run_backtest(df, which='full'):
    avg = seed_averaged(window(df, which))
    rows, curves, per_ticker = [], {}, []
    bh = buy_and_hold(avg)
    for cost in C.BACKTEST_COSTS_BPS:
        sr = pd.concat([strategy_returns(avg[avg['model'] != 'zero'], cost), bh], ignore_index=True)
        for (model, fs), g in sr.groupby(['model', 'feature_set'], sort=False):
            port = g.groupby('date')['ret'].mean().sort_index()
            turn = g.groupby('date')['trade'].mean().sort_index()
            rows.append({'model': model, 'feature_set': fs, 'cost_bps': cost, **perf(port.to_numpy(), turn.to_numpy()),
                         'avg_exposure': g['pos'].mean()})
            if cost == 10:
                curves[(model, fs)] = (1 + port).cumprod()
            for t, gt in g.groupby('ticker'):
                per_ticker.append({'model': model, 'feature_set': fs, 'cost_bps': cost, 'ticker': t,
                                   **perf(gt['ret'].to_numpy(), gt['trade'].to_numpy())})
    table = pd.DataFrame(rows)
    C.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(C.TABLES_DIR / f'backtest_portfolio_{which}.csv', index=False)
    pd.DataFrame(per_ticker).to_csv(C.TABLES_DIR / f'backtest_per_ticker_{which}.csv', index=False)
    cur = pd.DataFrame({f'{m}|{f}': s for (m, f), s in curves.items()})
    cur.to_csv(C.TABLES_DIR / f'backtest_equity_10bps_{which}.csv')
    return table, cur


if __name__ == '__main__':
    from .results import load_predictions, merge_parts
    merge_parts()
    t, _ = run_backtest(load_predictions())
    print(t.round(4).to_string())
