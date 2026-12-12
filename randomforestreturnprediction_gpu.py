# Bu biri halda ise biz yalnizca nece faiz artdigina gore qerar vererek irelileyeceyik

# burda beledir prediction( (gelecek vaxt - kecmis vaxt) / kecmis vaxt) 

from getthedata import get_amazon_data
from gpu_random_forest import RandomForestRegressor  # GPU (CUDA) version
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
import matplotlib.pyplot as plt


# 1. Get data
data = get_amazon_data()
data = data.sort_values('Date').reset_index(drop=True)

features = ['Open', 'High', 'Low', 'Close', 'Volume']

close = data['Close'].to_numpy()


# 2. Create X and Y without shift()
X = data[features].to_numpy()[:-1]

Y = (close[1:] - close[:-1]) / close[:-1]


# 3. Chronological train-test split
split = int(len(X) * 0.8)

X_train = X[:split - 1]
Y_train = Y[:split - 1]

X_test = X[split:]
Y_test = Y[split:]


# 4. Time Series Cross-Validation
tscv = TimeSeriesSplit(n_splits=5, gap=1)

scores = []

for fold, (train_idx, val_idx) in enumerate(
    tscv.split(X_train)
):

    model = RandomForestRegressor(
        n_estimators=100,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        X_train[train_idx],
        Y_train[train_idx]
    )

    val_returns = model.predict(X_train[val_idx])

    val_current = X_train[val_idx, 3]

    val_predicted = val_current * (1 + val_returns)

    val_actual = close[val_idx + 1]

    mae = mean_absolute_error(
        val_actual,
        val_predicted
    )

    scores.append(mae)

    print(f"Fold {fold + 1} Price MAE: ${mae:.4f}")


print(f"Average CV Price MAE: ${np.mean(scores):.4f}")


# 5. Final model training
model = RandomForestRegressor(
    n_estimators=100,
    max_features='sqrt',
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, Y_train)


# 6. Predict returns
predicted_returns = model.predict(X_test)

current_prices = X_test[:, 3]

predicted_prices = current_prices * (1 + predicted_returns)

actual_prices = close[split + 1:]


# 7. Evaluation
mae = mean_absolute_error(
    actual_prices,
    predicted_prices
)

rmse = np.sqrt(
    mean_squared_error(actual_prices, predicted_prices)
)

return_mae = mean_absolute_error(
    Y_test,
    predicted_returns
)

baseline_mae = mean_absolute_error(
    actual_prices,
    current_prices
)

baseline_return_mae = mean_absolute_error(
    Y_test,
    np.zeros_like(Y_test)
)

print(f"Test Price MAE: ${mae:.4f}")
print(f"Test Price RMSE: ${rmse:.4f}")
print(f"Test Return MAE: {return_mae * 100:.4f} percentage points")
print(f"Baseline Price MAE: ${baseline_mae:.4f}")
print(f"Baseline Return MAE: {baseline_return_mae * 100:.4f} percentage points")

directional_accuracy = np.mean(
    np.sign(predicted_returns) == np.sign(Y_test)
) * 100

print("Directional Accuracy:", directional_accuracy)
# 8. Visualization
plt.figure(figsize=(15, 6))

plt.plot(actual_prices, label='Actual Price')
plt.plot(predicted_prices, label='Predicted Price')

plt.xlabel('Trading Days')
plt.ylabel('Price ($)')
plt.title('Amazon Stock - Return Prediction')

plt.legend()
plt.show()