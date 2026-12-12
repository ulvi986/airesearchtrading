"""Load the frozen snapshot and build aligned per-ticker price frames."""
import json

import numpy as np
import pandas as pd

from . import config as C


def load_prices(snapshot_dir=C.SNAPSHOT_DIR):
    path = snapshot_dir / 'prices.parquet'
    if not path.exists():
        raise FileNotFoundError(f'{path} missing: run python -m paper_experiments.snapshot first')
    df = pd.read_parquet(path)
    df['date'] = pd.to_datetime(df['date'])
    return df


def load_metadata(snapshot_dir=C.SNAPSHOT_DIR):
    return json.loads((snapshot_dir / 'metadata.json').read_text())


def aligned_frames(prices, tickers=C.TICKERS):
    """Per-ticker OHLCV frames on the ^GSPC trading calendar, plus market and VIX close.

    Stocks must have a value on every calendar day from their first day (checked).
    VIX is aligned to the calendar with a forward fill (only past values, so causal).
    """
    wide = {t: g.set_index('date').sort_index() for t, g in prices.groupby('ticker')}
    cal = wide[C.MARKET].index
    market = wide[C.MARKET]['close'].reindex(cal)
    vix = wide[C.VIX]['close'].reindex(cal).ffill()
    frames = {}
    for t in tickers:
        f = wide[t].reindex(cal)
        first = f['close'].first_valid_index()
        f = f.loc[first:]
        if f[['open', 'high', 'low', 'close', 'volume']].isna().any().any():
            raise ValueError(f'{t}: missing values on market trading days')
        f = f.copy()
        f['market_close'] = market.loc[first:]
        f['vix_close'] = vix.loc[first:]
        frames[t] = f
    return frames


def dataset_summary(prices, tickers=C.TICKERS + [C.MARKET, C.VIX]):
    rows = []
    for t in tickers:
        g = prices[prices['ticker'] == t].sort_values('date')
        r = np.log(g['close']).diff().dropna()
        rows.append({
            'Ticker': t, 'First day': g['date'].iloc[0].date(), 'Last day': g['date'].iloc[-1].date(),
            'Trading days': len(g), 'Mean daily log return (%)': r.mean() * 100,
            'Std daily log return (%)': r.std() * 100,
            'Annualised volatility (%)': r.std() * np.sqrt(C.TRADING_DAYS) * 100,
            'Up days (%)': (r > 0).mean() * 100,
        })
    return pd.DataFrame(rows)
