from getthedata import get_amazon_data
from gpu_random_forest import RandomForestRegressor  # GPU (CUDA) version
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt


def add_market_data(data, start, end):
    data = data.copy()

    for ticker in ['QQQ', 'SPY', 'NVDA']:

        market = yf.download(
            ticker,
            start=start,
            end=end,
            interval='1d',
            auto_adjust=True,
            multi_level_index=False,
            progress=False
        )

        if market is None or market.empty:
            raise RuntimeError(f'No data for {ticker}')

        prices = market['Close'].copy()
        prices.index = pd.to_datetime(prices.index).normalize()

        prices = prices.sort_index().reindex(data['Date'])

        if prices.isna().any():
            raise ValueError(f'Missing {ticker} prices on AMZN trading dates')

        data[ticker + '_Return'] = (
            prices.pct_change(fill_method=None).to_numpy()
        )

    return data


def create_windows(values, close, window_size):

    X, Y = [], []

    for i in range(len(values) - window_size):

        window = values[i:i + window_size]

        current = close[i + window_size - 1]
        future = close[i + window_size]

        X.append(window.flatten())
        Y.append((future - current) / current)

    return np.array(X), np.array(Y)


def create_model():

    return RandomForestRegressor(
        n_estimators=100,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1
    )


def evaluate(X, Y, current, split, name):

    X_train = X[:split - 1]
    Y_train = Y[:split - 1]

    X_test = X[split:]
    Y_test = Y[split:]

    current_test = current[split:]

    print('\n' + name, '| X shape:', X.shape)

    # Time Series Cross Validation
    tscv = TimeSeriesSplit(n_splits=5, gap=1)

    for fold, (tr, val) in enumerate(
        tscv.split(X_train), 1
    ):

        model = create_model()

        model.fit(X_train[tr], Y_train[tr])

        pred = model.predict(X_train[val])

        direction = np.mean(
            np.sign(pred) == np.sign(Y_train[val])
        ) * 100

        print(f'Fold {fold} Direction: {direction:.2f}%')

    # Final Training
    model = create_model()

    model.fit(X_train, Y_train)

    # Prediction
    predicted_returns = model.predict(X_test)

    predicted_prices = current_test * (1 + predicted_returns)

    actual_prices = current_test * (1 + Y_test)

    # Evaluation
    print(
        'Price MAE:',
        mean_absolute_error(actual_prices, predicted_prices)
    )

    print(
        'Price RMSE:',
        np.sqrt(mean_squared_error(actual_prices, predicted_prices))
    )

    print(
        'Price R2:',
        r2_score(actual_prices, predicted_prices)
    )

    print(
        'Return MAE (pp):',
        mean_absolute_error(Y_test, predicted_returns) * 100
    )

    print(
        'Directional Accuracy (%):',
        np.mean(
            np.sign(predicted_returns) == np.sign(Y_test)
        ) * 100
    )

    print(
        'Naive Price MAE:',
        mean_absolute_error(actual_prices, current_test)
    )

    print('Always UP (%):', np.mean(Y_test > 0) * 100)
    print('Always DOWN (%):', np.mean(Y_test < 0) * 100)

    return predicted_prices


def main():

    start = '2010-01-01'

    # Exclude unfinished daily candles
    end = pd.Timestamp.now(
        tz='America/New_York'
    ).strftime('%Y-%m-%d')

    window_size = 5

    # Get Amazon data
    data = get_amazon_data(start=start, end=end)

    data = data.sort_values('Date').reset_index(drop=True)

    data['Date'] = pd.to_datetime(data['Date']).dt.normalize()

    # Amazon features
    base_features = [
        'Open',
        'High',
        'Low',
        'Close',
        'Volume'
    ]

    # External market features
    external_features = [
        'QQQ_Return',
        'SPY_Return',
        'NVDA_Return'
    ]

    # Add external data
    data = add_market_data(data, start, end)

    # Chronological split
    split = int((len(data) - 1) * 0.8) - window_size

    # Remove first row because return is NaN
    data = data.iloc[1:].reset_index(drop=True)

    close = data['Close'].to_numpy()

    # Experiment 1: Amazon only
    X_base, Y = create_windows(
        data[base_features].to_numpy(),
        close,
        window_size
    )

    # Experiment 2: Amazon + External Market
    X_external, _ = create_windows(
        data[base_features + external_features].to_numpy(),
        close,
        window_size
    )

    current = close[window_size - 1:-1]

    dates = data['Date'].iloc[window_size:].to_numpy()[split:]

    # Train first model
    base_pred = evaluate(
        X_base,
        Y,
        current,
        split,
        'AMZN only'
    )

    # Train second model
    ext_pred = evaluate(
        X_external,
        Y,
        current,
        split,
        'AMZN + External Market Data'
    )

    # Visualization
    plt.figure(figsize=(15, 6))

    plt.plot(
        dates,
        current[split:] * (1 + Y[split:]),
        label='Actual Price'
    )

    plt.plot(
        dates,
        base_pred,
        label='AMZN only'
    )

    plt.plot(
        dates,
        ext_pred,
        label='With external data'
    )

    plt.plot(
        dates,
        current[split:],
        label='Naive Baseline',
        alpha=0.5
    )

    plt.xlabel('Trading Days')
    plt.ylabel('Price ($)')
    plt.title('Amazon - External Market Data')
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()