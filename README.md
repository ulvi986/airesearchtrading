# Improving the Evaluation and Computational Efficiency of Stock Market Prediction with GPU Accelerated Machine Learning and Pretrained Foundation Models

Code for the paper by **Huseyn Qasimov** and **Ulvi Sherifzade** (Baku Engineering University), submitted to *Big Data Mining and Analytics*.

The paper compares classical baselines, tree ensembles, deep networks and the pretrained foundation model TimesFM 2.5 on next-day log returns of ten large US stocks, using one leakage-free, expanding walk-forward protocol. It measures accuracy, statistical significance against a random walk, profitability after trading costs, and CPU versus GPU computing time. No model significantly beat the random walk for any stock, while the GPU trained the deep models 27 to 37 times faster than the CPU.

- **Paper version of the code:** tag [`v1.0-paper`](https://github.com/ulvi986/airesearchtrading/tree/v1.0-paper)
- **Paper experiments:** folder [`paper_experiments/`](paper_experiments)
- The scripts and notebooks in the repository root are earlier work and are **not** the paper's experiments. See [Legacy experiments](#legacy-experiments).

## Repository structure

| Path | Contents |
|---|---|
| `paper_experiments/config.py` | Every fixed setting: tickers, dates, walk-forward protocol, seeds, model settings |
| `paper_experiments/snapshot.py` | Downloads the price data once and freezes it |
| `paper_experiments/data.py`, `features.py`, `scaling.py`, `splits.py` | Loading and alignment, feature sets A and B, scalers fitted on training data only, walk-forward blocks |
| `paper_experiments/models/` | `baselines.py` (zero return, historical mean), `arima.py`, `trees.py` (random forests, XGBoost), `deep.py` (LSTM, Transformer), `timesfm_model.py` |
| `paper_experiments/runner.py` | Walk-forward runs; resumable, one file per model, feature set, seed and ticker |
| `paper_experiments/results.py`, `metrics.py`, `evaluate.py`, `backtest.py` | Merging predictions, error metrics, Diebold-Mariano tests, long/flat trading backtest |
| `paper_experiments/benchmark.py` | CPU versus GPU speed benchmark, scaling test, `environment.json` |
| `paper_experiments/report.py` | All tables and figures |
| `paper_experiments/pipeline.py` | Runs the deep models, benchmarks, report and tests in sequence |
| `paper_experiments/rerun_check.py` | Reruns every model and compares with the saved predictions |
| `tests/` | Tests for leakage, splits, scalers, metrics and the backtest |
| Other files in the root | [Legacy experiments](#legacy-experiments) |

## Experimental setup

- **Target:** next-day log return of the adjusted closing price.
- **Walk-forward test:** expanding window; first training window 1,260 trading days; 34 test blocks of up to 63 days; every trained model is refitted before each block. The last 126 training days are used only for early stopping.
- **Test period:** 2018-07-10 to 2026-12-10 (2,118 days per stock).
- **Seeds:** 0, 1 and 2 for every model with randomness.
- **Hyperparameters:** fixed in `config.py`; none were tuned.

| Model | Implementation | Device | Feature sets |
|---|---|---|---|
| Zero return (random walk) | NumPy | CPU | none |
| Historical mean | NumPy | CPU | none |
| ARIMA | statsforecast `AutoARIMA` | CPU | none |
| Random Forest Regressor | scikit-learn `RandomForestRegressor` | CPU | A, B |
| Random Forest | XGBoost random forest mode | GPU (CUDA) | A, B |
| XGBoost | XGBoost `hist` | GPU (CUDA) | A, B |
| LSTM | PyTorch | GPU (CUDA) | B |
| Transformer | PyTorch | GPU (CUDA) | B |
| TimesFM 2.5 200M, zero shot | timesfm 3.0.2 | GPU (CUDA) | none |

Set A holds 20 return lags, 5- and 20-day rolling mean and standard deviation, and the log volume change. Set B adds five lags of S&P 500 returns and VIX changes. The deep models receive the same kinds of series as 128-day windows.

## Data

The paper uses daily adjusted Yahoo Finance prices for AMZN, AAPL, MSFT, GOOGL, META, NVDA, TSLA, NFLX, AMD and INTC, plus the S&P 500 index (`^GSPC`) and the VIX (`^VIX`), from 2013-01-02 to 2026-12-11. They were downloaded once with yfinance on 12 December 2026 and frozen.

**The snapshot is not in this repository** because Yahoo Finance's terms may not allow redistribution. The snapshot and the configuration file are available from the authors upon reasonable request; contact details are in the paper.

You can also download the same tickers and dates yourself (step 1 below). Expect **slightly different numbers**: Yahoo Finance revises its history and recalculates adjusted prices after later dividends and splits.

## Installation

You need Python 3.13 (the paper used 3.13.9), and an NVIDIA GPU with a driver that supports CUDA 12.8. The GPU models and the benchmark expect CUDA. The paper's results were produced on Windows 11.

```bash
git clone https://github.com/ulvi986/airesearchtrading.git
cd airesearchtrading
git checkout v1.0-paper

python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate

pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install xgboost==3.4.1 scikit-learn==1.10.0 statsforecast==2.1.1 timesfm==3.0.2 pandas==2.3.3 numpy==2.5.5 scipy==1.18.1 pyarrow==26.0.1 yfinance==1.8.0 matplotlib==3.11.2 huggingface_hub==2.7.0 safetensors==0.8.0 Jinja2==3.1.6 lxml==6.2.1 pytest==9.2.0
```

The first TimesFM run downloads the checkpoint `google/timesfm-2.5-200m-pytorch` from Hugging Face.

## Reproducing the paper

Run everything from the repository root, in this order.

**1. Put the frozen data in place**

- *With the authors' snapshot:* copy `prices.parquet` and `metadata.json` into `data/snapshot/`.
- *With a fresh download:*

  ```bash
  python -m paper_experiments.snapshot
  ```

The scaling test (Fig. 7) also needs prices of the current S&P 500 members in `data/snapshot_sp500/`. It measures time only, not accuracy:

```bash
python -m paper_experiments.snapshot --sp500
```

All experiments read these files and never download prices again. The script refuses to overwrite an existing snapshot unless you pass `--force`.

**2. Run the baselines, ARIMA, tree models and TimesFM**

```bash
python -m paper_experiments.runner --models zero,hist_mean,arima
python -m paper_experiments.runner --models rf_cpu,xgb,rf_gpu
python -m paper_experiments.runner --models timesfm
```

**3. Run the remaining stages**

```bash
python -m paper_experiments.pipeline
```

This runs the LSTM and Transformer, the speed benchmark, the scaling test, the report and the tests. On the paper's laptop the deep models took about 4 hours and the two benchmarks about 2 hours each. Keep the machine otherwise idle during the benchmarks. The stages can also be run one at a time:

```bash
python -m paper_experiments.runner --models lstm,transformer
python -m paper_experiments.benchmark speed
python -m paper_experiments.benchmark scaling
python -m paper_experiments.report
python -m pytest -q tests
```

The runner skips finished parts, so an interrupted run can be restarted with the same command. Once the predictions and timings exist, `python -m paper_experiments.report` alone rebuilds every table and figure.

**4. Optional: check reproducibility**

```bash
python -m paper_experiments.rerun_check
```

This reruns every model into a separate folder and compares the predictions with the first run. GPU training is not bit-for-bit reproducible, so small differences are expected for the GPU models.

### Configuration

The settings are defined in `paper_experiments/config.py`. The runner writes a copy of the settings it used to `results/paper/config.json`. That file is a **record, not an input**: compare yours with the authors' copy to confirm that the settings match.

### Outputs

Everything is written to `results/paper/`, which is not part of this repository.

| Output | Contents |
|---|---|
| `tables/` | Tables T1–T8 as CSV and LaTeX, plus the underlying metric, test and backtest files |
| `figures/` | Figures F1–F7 as 600 dpi PNG and TIFF |
| `predictions.parquet` | Every prediction: date, ticker, block, model, feature set, seed, actual and predicted return |
| `timing.csv` | Raw timings of the speed benchmark and scaling test |
| `walkforward_fit_times.csv` | Training and prediction time of every walk-forward block |
| `environment.json` | Hardware, driver and package versions |
| `config.json` | Record of the settings used |

| Script output | Content |
|---|---|
| T1 | Dataset summary |
| T2 | Model settings |
| T3 | Hardware and software |
| T4, T5 | Accuracy on the full test period and on the window from 2025-10-01, after the TimesFM 2.5 release |
| T6a, T6b | Diebold-Mariano tests against the random walk and between models |
| T7 | Trading backtest |
| T8 | CPU versus GPU time |
| F1 | Data pipeline and walk-forward design |
| F2 | Random forest trained on price levels (auxiliary experiment) |
| F3 | Directional accuracy per stock |
| F4 | Predicted versus actual returns of AMZN |
| F5 | Growth of the strategies at 10 basis points of cost |
| F6 | GPU speed-up per model |
| F7 | Training time versus number of stocks |

## Hardware and software used in the paper

| Component | Version |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB |
| CPU | Intel Core i7-14700HX |
| Operating system | Windows 11 |
| Python | 3.13.9 |
| PyTorch | 2.11.0+cu128 |
| XGBoost | 3.4.1 |
| scikit-learn | 1.10.0 |
| statsforecast | 2.1.1 |
| timesfm | 3.0.2 |
| pandas | 2.3.3 |
| NumPy | 2.5.5 |

## How to cite

> H. Qasimov and U. Sherifzade, "Improving the Evaluation and Computational Efficiency of Stock Market Prediction with GPU Accelerated Machine Learning and Pretrained Foundation Models," submitted to *Big Data Mining and Analytics*, 2026.

Citation metadata is in [`CITATION.cff`](CITATION.cff).

---

## Legacy experiments

> **These are not the paper's experiments.** The files below are earlier, exploratory work. They download fresh data on every run, mostly use a single train/test split, and produced none of the numbers in the paper.

Besides the scripts described below, the root folder holds GPU versions of them (`*_gpu.py`, `gpu_random_forest.py`) and two notebooks, `ResearchWithXGBoostAndGPU.ipynb` and `ResearchWithTransformerAndGPU.ipynb`. `CHANGES.md` describes the early changes.

<details>
<summary>Original README: predicting Amazon (AMZN) stock with Random Forest</summary>

### AI Research Trading: Predicting Amazon (AMZN) Stock with Random Forest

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

#### File map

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

---

#### How to run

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

#### `getthedata.py`: the data loader

```python
get_amazon_data(start='2010-01-01', end=None)
```

- Uses `yfinance` to download **daily** AMZN candles.
- `auto_adjust=True` adjusts prices for stock splits and dividends. Amazon did a 20-for-1 split in 2022, so without this the price series would have a large fake drop.
- Keeps only the `Open, High, Low, Close, Volume` columns, drops rows with missing values, sorts by date and turns the date index into a normal `Date` column.
- Raises an error if nothing was downloaded.
- Run on its own, it saves `amazon_data.csv` and prints the first rows and the table's shape.

---

#### Steps shared by all the experiments

Every experiment follows the same pattern, so it is explained once here.

##### 1. Supervised learning setup
- **X (input):** what we know at the end of day *t*.
- **Y (target):** something about day *t+1*.

The scripts build this by slicing arrays, without `shift()`:
```python
X = features[:-1]   # day 0 .. day n-2
Y = close[1:]       # day 1 .. day n-1   (each X row is paired with the NEXT day)
```

##### 2. Chronological train/test split (80/20)
In time-series work you must **never shuffle**. Doing so would train the model on the future and test it on the past. The first 80% of days is used for training and the last 20% for testing.

```python
X_train = X[:split - 1]   # note the "- 1"
X_test  = X[split:]
```
The `- 1` leaves out one sample between train and test. The last training row's target (tomorrow's close) is the same number as the first test row's `Close` input. The one-sample gap stops that value from crossing between the two sets.

##### 3. Time-series cross-validation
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

##### 4. The model
```python
RandomForestRegressor(n_estimators=100, max_features='sqrt', random_state=42, n_jobs=-1)
```
- `n_estimators=100`: 100 decision trees, with their predictions averaged.
- `max_features='sqrt'`: each split looks at a random √(number of features) subset of features. This makes the trees more varied.
- `random_state=42`: a fixed seed, so results can be reproduced.
- `n_jobs=-1`: use all CPU cores.

##### 5. Metrics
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

#### Experiment 1: `randomforestbaseline.py` (predicting the price)

**Input:** today's `Open, High, Low, Close, Volume`
**Target:** tomorrow's `Close` in dollars

Steps: cross-validate, train on the full training set, test, then compare with the naive baseline (`X_test[:, 3]`, today's close). It also prints:
```
Train minimum / Train maximum / Test maximum / Prediction maximum
```
These print-outs exist to show **the main finding of this experiment.**

##### The extrapolation problem
See `randomforestbaselinereport.txt` and `extrapolationproblemformula.png`.

A decision tree sends an input down a chain of if/else rules to a leaf. It then predicts the **average of the training targets stored in that leaf**. A Random Forest averages many such trees. So:

$$\hat{y} \in [\min(Y_{train}),\ \max(Y_{train})]$$

**A Random Forest can never predict a value outside the range it saw during training.** AMZN has risen a lot over time, so the test period (the last 20%) contains prices higher than anything in the training period. The model's prediction hits a ceiling at roughly the training maximum. On the chart, the predicted line goes flat while the actual price keeps rising. Unlike linear regression, the model does not learn a general mathematical rule that it could continue beyond the training range.

---

#### Experiment 2: `randomforestreturnprediction.py` (predicting the return)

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

##### Why it looks too good: one-step-ahead forecasting
See `randomforestReturnPredictionbaselinereport.txt`.

The predicted price line now follows the actual price almost perfectly. **That is misleading.** Each prediction starts from the *real* closing price of the day before, so even a model that always predicts "0% change" would look almost perfect on a chart. This setup is called **one-step-ahead forecasting**: the model only ever predicts one day ahead, and real data corrects it every day.

It cannot answer "today is day 1, what will the price be on day 5?" To do that, it would have to predict day 2, feed its own prediction back in to predict day 3, and so on (recursive or multi-step forecasting). Errors would build up along the way.

So the useful numbers here are **return MAE vs. the 0% baseline** and **directional accuracy**, not how good the price chart looks.

##### Why directional accuracy is low
- The model looks for a pattern between today's numbers and tomorrow's direction. If the average daily return is close to 0%, the safest prediction is "no change".
- Very similar inputs are often followed by opposite outcomes, so there is no stable rule to learn.
- Much of what moves a stock is not in the price history at all: company news, earnings, internal events. The model cannot see any of that.

---

#### Experiment 3: `randomforestSlidingWindow.py` (5-day sliding window)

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

#### Experiment 4: `randomforestExternalData.py` (adding market data)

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

#### Main findings so far

1. **Random Forest cannot extrapolate.** Predicting raw prices on a stock that keeps rising fails, because predictions are stuck inside the training range.
2. **Predicting returns fixes the ceiling.** The target stays in the same range over time.
3. **A good-looking price chart can mislead.** With one-step-ahead forecasting, any model that starts from yesterday's real close looks accurate. Judge models on **directional accuracy versus Always UP**, and on **return MAE versus the 0% baseline**.
4. **Daily direction is hard to predict from price history alone.** News and fundamentals drive a lot of the movement. Adding market context (QQQ/SPY/NVDA) is the first attempt to give the model more information.

#### Known limitations and possible next steps

- **Raw prices and volume are still used as inputs.** The *target* is now a return, but the inputs `Open/High/Low/Close/Volume` are still raw values that keep rising over time. In the test period these inputs are outside the training range, so the trees treat them all like "the highest prices I saw". Converting inputs into relative features would probably help. Examples: returns, `High/Close`, `Close/Close_5d_ago`, volume divided by its moving average.
- **One fixed split.** The model is trained once and tested on the whole final 20%. Walk-forward testing (retraining as time moves forward) would be closer to real trading.
- **No trading simulation yet.** Directional accuracy does not account for how large each move is, or for trading costs. A simple backtest (go long when the prediction is above 0) would show whether the signal makes money.
- **No hyperparameter tuning.** Every model uses the same default settings.
- `distributedmanagementrandomforestregressor.py` is empty. Its name suggests a plan to train the forest in a distributed or parallel way.

</details>
