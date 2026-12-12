# AI Research Trading: Predicting Amazon (AMZN) Stock with Random Forest

This folder is a set of small, step-by-step experiments. Each one predicts **tomorrow's** Amazon closing price with scikit-learn's `RandomForestRegressor`. Each script fixes a problem found in the one before it:

```
1. randomforestbaseline.py          predict tomorrow's PRICE directly
          │  problem: Random Forest cannot extrapolate
          ▼
2. randomforestreturnprediction.py  predict tomorrow's RETURN (% change) instead
          │  question: does looking at more than one day help?
          ▼
3. randomforestSlidingWindow.py     use the last 5 days as input (sliding window)
          │  question: does the wider market help?
          ▼
4. randomforestExternalData.py      add QQQ, SPY and NVDA returns, compare with/without
```

---

## File map

| File | What it is |
|---|---|
| `getthedata.py` | Downloads daily AMZN price data from Yahoo Finance. Every other script uses it. |
| `randomforestbaseline.py` | Experiment 1: price prediction |
| `randomforestreturnprediction.py` | Experiment 2: return prediction |
| `randomforestSlidingWindow.py` | Experiment 3: 5-day sliding window + return prediction |
| `randomforestExternalData.py` | Experiment 4: adds outside market data and compares |
| `distributedmanagementrandomforestregressor.py` | **Empty**: a placeholder for a future experiment |
| `randomforestbaselinereport.txt` | Notes (in Azerbaijani) on the extrapolation problem found in Experiment 1 |
| `randomforestReturnPredictionbaselinereport.txt` | Notes (in Azerbaijani) on one-step-ahead forecasting and directional accuracy |
| `extrapolationproblemformula.png` | The formula `ŷ ∈ [min(Y_train), max(Y_train)]` |
| `returnprediction.png` | A diagram comparing price prediction with return prediction |
| `__pycache__/` | Python's compiled cache. It was committed by accident and can be deleted and added to `.gitignore`. |

---

## How to run

```bash
pip install yfinance scikit-learn numpy pandas matplotlib

python getthedata.py                      # optional: saves amazon_data.prints a preview
python randomforestbaseline.py
python randomforestreturnprediction.py
python randomforestSlidingWindow.py
python randomforestExternalData.py
```

Each experiment downloads fresh data from 2010-01-01 to today, prints its metrics and opens a matplotlib chart. The data grows every day, so the numbers change slightly from run to run.

---

## `getthedata.py`: the data loader

```python
get_amazon_data(start='2010-01-01', end=None)
```

- Uses `yfinance` to download **daily** AMZN candles.
- `auto_adjust=True` adjusts prices for stock splits and dividends. Amazon did a 20-for-1 split in 2022, so without this the price series would have a large fake drop.
- Keeps only the `Open, High, Low, Close, Volume` columns, drops rows with missing values, sorts by date and turns the date index into a normal `Date` column.
- Raises an error if nothing was downloaded.
- Run on its own, it saves `amazon_data.csv` and prints the first rows and the table's shape.

---

## Steps shared by all the experiments

Every experiment follows the same pattern, so it is explained once here.

### 1. Supervised learning setup
- **X (input):** what we know at the end of day *t*.
- **Y (target):** something about day *t+1*.

The scripts build this by slicing arrays, without `shift()`:
```python
X = features[:-1]   # day 0 .. day n-2
Y = close[1:]       # day 1 .. day n-1   (each X row is paired with the NEXT day)
```

### 2. Chronological train/test split (80/20)
In time-series work you must **never shuffle**. Doing so would train the model on the future and test it on the past. The first 80% of days is used for training and the last 20% for testing.

```python
X_train = X[:split - 1]   # note the "- 1"
X_test  = X[split:]
```
The `- 1` leaves out one sample between train and test. The last training row's target (tomorrow's close) is the same number as the first test row's `Close` input. The one-sample gap stops that value from crossing between the two sets.

### 3. Time-series cross-validation
```python
TimeSeriesSplit(n_splits=5, gap=1)
```
This splits the training data into 5 folds that grow forward in time:
```
fold 1: [train]           [val]
fold 2: [train   train]         [val]
fold 3: [train   train   train]       [val]
...
```
The model is always validated on data that comes **after** the data it was trained on, just as in real trading. `gap=1` leaves out one sample between train and validation for the same reason as above.

### 4. The model
```python
RandomForestRegressor(n_estimators=100, max_features='sqrt', random_state=42, n_jobs=-1)
```
- `n_estimators=100`: 100 decision trees, with their predictions averaged.
- `max_features='sqrt'`: each split looks at a random √(number of features) subset of features. This makes the trees more varied.
- `random_state=42`: a fixed seed, so results can be reproduced.
- `n_jobs=-1`: use all CPU cores.

### 5. Metrics
| Metric | Meaning |
|---|---|
| **MAE** | Mean Absolute Error: the average dollar error. |
| **RMSE** | Root Mean Squared Error: like MAE, but punishes large errors more. |
| **R²** | How much of the price variation is explained (1.0 is perfect). |
| **Return MAE (pp)** | Average error of the predicted % change, in percentage points. |
| **Directional Accuracy** | The % of days where the model got up or down right. **This is the number that matters most for trading.** |
| **Naive baseline** | "Tomorrow's price = today's price." Any model must beat this to be useful. |
| **Always UP / Always DOWN** | The accuracy you would get by always guessing up (or always down). Directional accuracy must beat these to mean anything. |

---

## Experiment 1: `randomforestbaseline.py` (predicting the price)

**Input:** today's `Open, High, Low, Close, Volume`
**Target:** tomorrow's `Close` in dollars

Steps: cross-validate, train on the full training set, test, then compare with the naive baseline (`X_test[:, 3]`, today's close). It also prints:
```
Train minimum / Train maximum / Test maximum / Prediction maximum
```
These print-outs exist to show **the main finding of this experiment.**

### The extrapolation problem
See `randomforestbaselinereport.txt` and `extrapolationproblemformula.png`.

A decision tree sends an input down a chain of if/else rules to a leaf. It then predicts the **average of the training targets stored in that leaf**. A Random Forest averages many such trees. So:

$$\hat{y} \in [\min(Y_{train}),\ \max(Y_{train})]$$

**A Random Forest can never predict a value outside the range it saw during training.** AMZN has risen a lot over time, so the test period (the last 20%) contains prices higher than anything in the training period. The model's prediction hits a ceiling at roughly the training maximum. On the chart, the predicted line goes flat while the actual price keeps rising. Unlike linear regression, the model does not learn a general mathematical rule that it could continue beyond the training range.

---

## Experiment 2: `randomforestreturnprediction.py` (predicting the return)

**Fix:** predict the **percentage change** instead of the price:

$$Y_t = \frac{Close_{t+1} - Close_t}{Close_t}$$

then convert it back to a price:

$$\widehat{Close}_{t+1} = Close_t \times (1 + \widehat{return})$$

Daily returns stay in roughly the same range (around ±5%) whether AMZN trades at $10 or $250. That removes the extrapolation ceiling. `returnprediction.png` shows this:

| | Price prediction | Return prediction |
|---|---|---|
| Input | $250 | $250 |
| Model learns | "max price I've seen is $185" | "+2%" |
| Output | **$185** ❌ | 250 × 1.02 = **$255** ✅ |

The script reports price MAE/RMSE, return MAE, both naive baselines (price = today, return = 0%) and **directional accuracy**.

### Why it looks too good: one-step-ahead forecasting
See `randomforestReturnPredictionbaselinereport.txt`.

The predicted price line now follows the actual price almost perfectly. **That is misleading.** Each prediction starts from the *real* closing price of the day before, so even a model that always predicts "0% change" would look almost perfect on a chart. This setup is called **one-step-ahead forecasting**: the model only ever predicts one day ahead, and real data corrects it every day.

It cannot answer "today is day 1, what will the price be on day 5?" To do that, it would have to predict day 2, feed its own prediction back in to predict day 3, and so on (recursive or multi-step forecasting). Errors would build up along the way.

So the useful numbers here are **return MAE vs. the 0% baseline** and **directional accuracy**, not how good the price chart looks.

### Why directional accuracy is low
- The model looks for a pattern between today's numbers and tomorrow's direction. If the average daily return is close to 0%, the safest prediction is "no change".
- Very similar inputs are often followed by opposite outcomes, so there is no stable rule to learn.
- Much of what moves a stock is not in the price history at all: company news, earnings, internal events. The model cannot see any of that.

---

## Experiment 3: `randomforestSlidingWindow.py` (5-day sliding window)

**Idea:** give the model a short history instead of a single day.

```python
window_size = 5
X[i] = flatten(OHLCV for days i … i+4)     # 5 days × 5 features = 25 inputs
Y[i] = return from day i+4 to day i+5
```
(The comment in the code says "looks at 6 days, predicts the 7th". With `window_size = 5`, it actually looks at **5** days and predicts the **6th**.)

Details worth knowing:
- `X_test[:, -2]` gets today's close. In the flattened window, the last 5 values are day *i+4*'s `[O, H, L, C, V]`, so index `-2` is `Close`.
- The split `int((n-1)*0.8) - (window_size-1)` is chosen so the **test period covers the same days as in Experiments 1 and 2**. That makes the results directly comparable.
- It adds **R²**, prints **Always UP / Always DOWN**, and plots the naive baseline next to the prediction.

---

## Experiment 4: `randomforestExternalData.py` (adding market data)

**Idea:** AMZN usually moves with the rest of the market. Adding market information might improve direction prediction.

`add_market_data()` downloads three more tickers and adds each one's **daily return** as a feature:

| Ticker | What it represents |
|---|---|
| `QQQ` | Nasdaq-100 (big tech) |
| `SPY` | S&P 500 (the whole US market) |
| `NVDA` | Nvidia (an AI/tech leader) |

- Their prices are matched to AMZN trading dates. If any date is missing, the script stops with an error instead of quietly filling the gap.
- The first row is dropped because its return is `NaN`, since there is no previous day.
- `end` is set to *today in New York time* so that **today's unfinished candle is left out**.

It then runs the **same pipeline twice**, through the reusable `evaluate()` function:
1. **AMZN only:** 5 days × 5 features = 25 inputs
2. **AMZN + external:** 5 days × 8 features = 40 inputs

Both versions use the same split, the same targets and the same test period, so only the features differ. In this script, cross-validation reports **directional accuracy** per fold instead of MAE, because direction is what matters. The final chart shows actual price, both models and the naive baseline against real dates.

> Note: all market returns are for **day t and earlier**, and the target is day t+1, so there is no look-ahead leak. A market return *for* day t+1 would be a leak, because you cannot know it before the close.

---

## Main findings so far

1. **Random Forest cannot extrapolate.** Predicting raw prices on a stock that keeps rising fails, because predictions are stuck inside the training range.
2. **Predicting returns fixes the ceiling.** The target stays in the same range over time.
3. **A good-looking price chart can mislead.** With one-step-ahead forecasting, any model that starts from yesterday's real close looks accurate. Judge models on **directional accuracy versus Always UP**, and on **return MAE versus the 0% baseline**.
4. **Daily direction is hard to predict from price history alone.** News and fundamentals drive a lot of the movement. Adding market context (QQQ/SPY/NVDA) is the first attempt to give the model more information.

## Known limitations and possible next steps

- **Raw prices and volume are still used as inputs.** The *target* is now a return, but the inputs `Open/High/Low/Close/Volume` are still raw values that keep rising over time. In the test period these inputs are outside the training range, so the trees treat them all like "the highest prices I saw". Converting inputs into relative features would probably help. Examples: returns, `High/Close`, `Close/Close_5d_ago`, volume divided by its moving average.
- **One fixed split.** The model is trained once and tested on the whole final 20%. Walk-forward testing (retraining as time moves forward) would be closer to real trading.
- **No trading simulation yet.** Directional accuracy does not account for how large each move is, or for trading costs. A simple backtest (go long when the prediction is above 0) would show whether the signal makes money.
- **No hyperparameter tuning.** Every model uses the same default settings.
- `distributedmanagementrandomforestregressor.py` is empty. Its name suggests a plan to train the forest in a distributed or parallel way.
- Housekeeping: add a `requirements.txt` and a `.gitignore` that covers `__pycache__/` and `amazon_data.csv`.
