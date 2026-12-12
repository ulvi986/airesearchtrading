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


# 2. Create X and Y without shift()
X = data[features].to_numpy()[:-1]
Y = data['Close'].to_numpy()[1:]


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

    predictions = model.predict(X_train[val_idx])

    mae = mean_absolute_error(
        Y_train[val_idx],
        predictions
    )

    scores.append(mae)

    print(f"Fold {fold + 1} MAE: {mae:.4f}")


print(f"Average CV MAE: {np.mean(scores):.4f}")


# 5. Final model training
# 100 decision tree yaradilir
# n_jobs = -1 butun cpu nuvelerinden istifadeye verilir
# random_state = seed
# n_split = 5 cross validation

model = RandomForestRegressor(
    n_estimators=100,
    max_features='sqrt',
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, Y_train)


# 6. Final test
predictions = model.predict(X_test)

mae = mean_absolute_error(Y_test, predictions)
rmse = np.sqrt(mean_squared_error(Y_test, predictions))

print(f"Test MAE: {mae:.4f}")
print(f"Test RMSE: {rmse:.4f}")


# 7. Naive baseline
baseline = X_test[:, 3]

baseline_mae = mean_absolute_error(Y_test, baseline)

print(f"Baseline MAE: {baseline_mae:.4f}")

print("Train minimum:", Y_train.min())
print("Train maximum:", Y_train.max())

print("Test maximum:", Y_test.max())
print("Prediction maximum:", predictions.max())

# 8. Visualization
plt.figure(figsize=(15, 6))

plt.plot(Y_test, label='Actual Price')
plt.plot(predictions, label='Predicted Price')

plt.xlabel('Trading Days')
plt.ylabel('Price ($)')
plt.title('Amazon Stock Prediction')

plt.legend()
plt.show()