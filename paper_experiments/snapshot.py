"""Download the frozen data snapshot once. Experiments only read it, never re-download.

    python -m paper_experiments.snapshot            # main snapshot (10 tickers + ^GSPC + ^VIX)
    python -m paper_experiments.snapshot --sp500    # extra snapshot for the scaling test
"""
import argparse
import datetime as dt
import json
import time

import pandas as pd
import yfinance as yf

from . import config as C

COLS = ['Open', 'High', 'Low', 'Close', 'Volume']


def download_one(ticker, start=C.START, end_inclusive=C.END_INCLUSIVE, tries=6):
    end = (pd.Timestamp(end_inclusive) + pd.DateOffset(days=1)).strftime('%Y-%m-%d')
    for attempt in range(tries):
        df = yf.download(ticker, start=start, end=end, interval='1d', auto_adjust=True,
                         multi_level_index=False, progress=False)
        if df is not None and not df.empty:
            df = df[COLS].dropna().sort_index()
            df.index = pd.to_datetime(df.index).normalize()
            out = df.reset_index().rename(columns={'Date': 'date', 'index': 'date'})
            out.columns = [c.lower() for c in out.columns]
            out.insert(1, 'ticker', ticker)
            return out
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f'No data downloaded for {ticker}')


def save_snapshot(tickers, out_dir, force=False, allow_missing=False):
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / 'prices.parquet'
    if path.exists() and not force:
        raise SystemExit(f'{path} exists: the snapshot is frozen. Use --force only to rebuild on purpose.')
    frames, failed = [], []
    for i, t in enumerate(tickers, 1):
        try:
            frames.append(download_one(t))
        except RuntimeError:
            if not allow_missing:
                raise
            failed.append(t)
        if i % 25 == 0:
            print(f'{i}/{len(tickers)} downloaded')
    prices = pd.concat(frames, ignore_index=True)
    prices.to_parquet(path, index=False)
    meta = {
        'source': 'Yahoo Finance via yfinance', 'yfinance_version': yf.__version__,
        'downloaded_at': dt.datetime.now().isoformat(timespec='seconds'),
        'start': C.START, 'end_inclusive': C.END_INCLUSIVE, 'auto_adjust': True,
        'tickers': sorted(prices['ticker'].unique().tolist()), 'failed_tickers': failed,
        'rows_total': int(len(prices)),
        'per_ticker': {t: {'rows': int(len(g)), 'first': str(g['date'].min().date()), 'last': str(g['date'].max().date())}
                       for t, g in prices.groupby('ticker')},
    }
    (out_dir / 'metadata.json').write_text(json.dumps(meta, indent=1))
    return prices, meta


def sp500_members():
    # Current S&P 500 constituents (survivorship bias: used for timing only)
    import io
    import urllib.request
    req = urllib.request.Request('https://en.wikipedia.org/wiki/List_of_S%26P_500_companies',
                                 headers={'User-Agent': 'Mozilla/5.0 (research script)'})
    html = urllib.request.urlopen(req, timeout=60).read().decode('utf-8')
    table = pd.read_html(io.StringIO(html))[0]
    return [s.replace('.', '-') for s in table['Symbol'].tolist()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sp500', action='store_true')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    if a.sp500:
        members = sp500_members()
        tickers = list(dict.fromkeys(C.TICKERS + [m for m in members if m not in C.TICKERS]))
        _, meta = save_snapshot(tickers, C.SP500_SNAPSHOT_DIR, force=a.force, allow_missing=True)
    else:
        _, meta = save_snapshot(C.TICKERS + [C.MARKET, C.VIX], C.SNAPSHOT_DIR, force=a.force)
    print(json.dumps({k: v for k, v in meta.items() if k != 'per_ticker'}, indent=1))


if __name__ == '__main__':
    main()
