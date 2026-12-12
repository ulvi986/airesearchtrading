import os

import pandas as pd
import yfinance as yf


# 10 sirketin ticker-i (Big Tech)
TICKERS = [
    'AMZN',  # Amazon
    'AAPL',  # Apple
    'MSFT',  # Microsoft
    'GOOGL', # Alphabet (Google)
    'META',  # Meta (Facebook)
    'NVDA',  # Nvidia
    'TSLA',  # Tesla
    'NFLX',  # Netflix
    'AMD',   # AMD
    'INTC',  # Intel
]

FEATURES = ['Open', 'High', 'Low', 'Close', 'Volume']


def get_stock_data(ticker, start='2010-01-01', end=None):
    # Bir sirketin gunluk OHLCV datasini yukleyir

    data = yf.download(
        ticker,
        start=start,
        end=end,
        interval='1d',
        auto_adjust=True,
        multi_level_index=False,
        progress=False
    )

    if data is None or data.empty:
        raise RuntimeError(f'No {ticker} stock data was downloaded.')

    data = data[FEATURES]
    data = data.dropna().sort_index().reset_index()

    return data


def get_all_data(tickers=TICKERS, start='2010-01-01', end=None):
    # Butun sirketlerin datasini yukleyir
    # Netice: {'AMZN': DataFrame, 'AAPL': DataFrame, ...}

    all_data = {}

    for ticker in tickers:
        all_data[ticker] = get_stock_data(ticker, start=start, end=end)

    return all_data


def get_amazon_data(start='2010-01-01', end=None):
    # Kohne scriptler ucun saxlanilib (randomforest*.py bunu istifade edir)
    return get_stock_data('AMZN', start=start, end=end)


if __name__ == '__main__':
    os.makedirs('data', exist_ok=True)

    all_data = get_all_data()

    for ticker, data in all_data.items():
        data.to_csv(os.path.join('data', f'{ticker}.csv'), index=False)
        print(
            f'{ticker:6s} rows: {len(data):5d} | '
            f'{data["Date"].iloc[0].date()} -> {data["Date"].iloc[-1].date()}'
        )

    # Butun sirketler bir faylda (long format, Ticker sutunu ile)
    combined = pd.concat(
        [data.assign(Ticker=ticker) for ticker, data in all_data.items()],
        ignore_index=True
    )
    combined = combined[['Date', 'Ticker'] + FEATURES]
    combined.to_csv(os.path.join('data', 'all_stocks.csv'), index=False)

    print('Combined shape:', combined.shape)
