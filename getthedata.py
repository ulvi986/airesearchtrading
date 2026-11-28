import yfinance as yf


def get_amazon_data(start='2010-01-01', end=None):

    data = yf.download(
        'AMZN',
        start=start,
        end=end,
        interval='1d',
        auto_adjust=True,
        multi_level_index=False,
        progress=False
    )

    if data is None or data.empty:
        raise RuntimeError('No Amazon stock data was downloaded.')

    data = data[['Open', 'High', 'Low', 'Close', 'Volume']]
    data = data.dropna().sort_index().reset_index()

    return data


if __name__ == '__main__':
    data = get_amazon_data()
    data.to_csv('amazon_data.csv', index=False)
    print(data.head())
    print(data.shape)