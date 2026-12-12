"""Features known at the close of day t, and the target y_t = ln(Close_{t+1} / Close_t).

Every feature for day t uses only data up to day t (VIX: up to day t-1, because the VIX
session closes 15 minutes after the stock market; see program/docs/adr/0006-vix-lag.md).
"""
import numpy as np
import pandas as pd

from . import config as C

SEQ_COLS_A = ['ret', 'dvol']
SEQ_COLS_B = ['ret', 'dvol', 'mkt_ret', 'vix_chg']


def base_series(f):
    out = pd.DataFrame(index=f.index)
    out['ret'] = np.log(f['close']).diff()
    vol = f['volume'].astype(float).where(f['volume'] > 0)  # zero volume -> treated as missing
    out['dvol'] = np.log(vol).diff().fillna(0.0)
    out['mkt_ret'] = np.log(f['market_close']).diff()
    out['vix_chg'] = np.log(f['vix_close']).diff().shift(1)  # extra one-day lag
    out['target'] = out['ret'].shift(-1)
    return out


def tabular_features(s, feature_set):
    cols = {}
    for k in range(1, C.N_RETURN_LAGS + 1):
        cols[f'ret_lag{k}'] = s['ret'].shift(k - 1)
    for w in (5, 20):
        cols[f'ret_mean{w}'] = s['ret'].rolling(w).mean()
        cols[f'ret_std{w}'] = s['ret'].rolling(w).std()
    cols['dvol'] = s['dvol']
    if feature_set == 'B':
        for k in range(1, C.N_MARKET_LAGS + 1):
            cols[f'mkt_lag{k}'] = s['mkt_ret'].shift(k - 1)
            cols[f'vix_lag{k}'] = s['vix_chg'].shift(k - 1)
    return pd.DataFrame(cols, index=s.index)


class TickerData:
    """All model inputs for one ticker on one set of sample days.

    sample days = days where every feature (set B), a full SEQ_LEN window and the target exist.
    """

    def __init__(self, ticker, frame):
        self.ticker = ticker
        s = base_series(frame)
        self.series = s
        self.XA_full = tabular_features(s, 'A')
        self.XB_full = tabular_features(s, 'B')
        seq = s[SEQ_COLS_B]
        valid_seq = seq.notna().all(axis=1).astype(int).rolling(C.SEQ_LEN).sum() == C.SEQ_LEN
        ok = self.XB_full.notna().all(axis=1) & valid_seq & s['target'].notna()
        self.mask = ok
        self.dates = s.index[ok]
        self.pos = np.flatnonzero(ok.to_numpy())  # calendar positions of sample days
        self.XA = self.XA_full.to_numpy()[self.pos]
        self.XB = self.XB_full.to_numpy()[self.pos]
        self.y = s['target'].to_numpy()[self.pos]
        self.seq_values = seq.to_numpy()  # full calendar, NaN only before the first sample window
        self.returns = s['ret'].to_numpy()  # full calendar

    def X(self, feature_set):
        return self.XA if feature_set == 'A' else self.XB

    def seq_cols(self, feature_set):
        return [SEQ_COLS_B.index(c) for c in (SEQ_COLS_A if feature_set == 'A' else SEQ_COLS_B)]


def build_all(frames):
    data = {t: TickerData(t, f) for t, f in frames.items()}
    # Use the same sample days for every ticker (common protocol)
    common = None
    for d in data.values():
        common = d.dates if common is None else common.intersection(d.dates)
    for d in data.values():
        keep = d.dates.isin(common)
        d.dates, d.pos = d.dates[keep], d.pos[keep]
        d.XA, d.XB, d.y = d.XA[keep], d.XB[keep], d.y[keep]
    return data
