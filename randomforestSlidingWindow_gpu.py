from getthedata import get_amazon_data
from gpu_random_forest import RandomForestRegressor  # GPU (CUDA) version
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import matplotlib.pyplot as plt

# Sliding window odur ki model kecmis datalara baxaraq gelecek datalari oyrenmeye cehd edir
# Burada meselen evvel ki 6 gune baxir ve gelecek 7 ci gunu bizim ucun texmin edir



# 1. Get data
data = get_amazon_data()
data = data.sort_values('Date').reset_index(drop=True)

features = ['Open', 'High', 'Low', 'Close', 'Volume']

values = data[features].to_numpy()
close = data['Close'].to_numpy()

window_size = 5


# 2. Sliding Window
def create_windows(values, close, window_size):

    X, Y = [], []

    for i in range(len(values) - window_size):

        window = values[i:i + window_size]

        current = close[i + window_size - 1]
        future = close[i + window_size]

        target = (future - current) / current

        X.append(window.flatten())
        Y.append(target)

    return np.array(X), np.array(Y)


X, Y = create_windows(values, close, window_size)

print("X shape:", X.shape)
print("Y shape:", Y.shape)


# 3. Chronological Split
split = int((len(close) - 1) * 0.8) - (window_size - 1)

X_train = X[:split - 1]
Y_train = Y[:split - 1]

X_test = X[split:]
Y_test = Y[split:]


# 4. Create Model
def create_model():

    return RandomForestRegressor(
        n_estimators=100,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1
    )


# 5. Time Series Cross-Validation
tscv = TimeSeriesSplit(n_splits=5, gap=1)

for fold, (train_idx, val_idx) in enumerate(tscv.split(X_train)):

    model = create_model()

    model.fit(
        X_train[train_idx],
        Y_train[train_idx]
    )

    val_pred = model.predict(X_train[val_idx])

    val_current = X_train[val_idx, -2]

    val_mae = mean_absolute_error(
        val_current * (1 + Y_train[val_idx]),
        val_current * (1 + val_pred)
    )

    print(f"Fold {fold + 1} Price MAE: {val_mae:.4f}")


# 6. Final Training
model = create_model()

model.fit(X_train, Y_train)


# 7. Prediction
predicted_returns = model.predict(X_test)

current_prices = X_test[:, -2]

predicted_prices = current_prices * (1 + predicted_returns)

actual_prices = close[split + window_size:]


# 8. Evaluation
mae = mean_absolute_error(actual_prices, predicted_prices)

rmse = np.sqrt(
    mean_squared_error(actual_prices, predicted_prices)
)

r2 = r2_score(actual_prices, predicted_prices)

return_mae = mean_absolute_error(Y_test, predicted_returns)

directional_accuracy = np.mean(
    np.sign(predicted_returns) == np.sign(Y_test)
) * 100

baseline_mae = mean_absolute_error(actual_prices, current_prices)

print("MAE:", mae)
print("RMSE:", rmse)
print("R2:", r2)
print("Return MAE:", return_mae * 100)
print("Directional Accuracy:", directional_accuracy)
print("Baseline MAE:", baseline_mae)

print("Always UP:", np.mean(Y_test > 0) * 100)
print("Always DOWN:", np.mean(Y_test < 0) * 100)


# 9. Visualization
plt.figure(figsize=(15, 6))

plt.plot(actual_prices, label='Actual Price')
plt.plot(predicted_prices, label='Predicted Price')
plt.plot(current_prices, label='Naive Baseline', alpha=0.5)

plt.xlabel('Trading Days')
plt.ylabel('Price ($)')
plt.title('Amazon - Sliding Window + Return Prediction')

plt.legend()
plt.show()