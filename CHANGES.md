# Changes

This file records what changed in the repository, newest first.

---

## 2026-11-29: `1800bb2` "For Research Paper"

**Added:** `ResearchWithTransformerAndGPU.ipynb`, a Google Colab notebook that runs on a CUDA GPU.

This replaces the Random Forest with a **Transformer neural network written in PyTorch**. It still forecasts Amazon (AMZN) one trading day ahead. It is the first experiment in the repo that is not a Random Forest. It also fixes the main limitation listed in the README: the old scripts fed raw prices into the model.

### What changed compared with the Random Forest scripts

| | Random Forest scripts (`7b8c1e3`) | Transformer notebook (`1800bb2`) |
|---|---|---|
| Library | scikit-learn | PyTorch on a GPU, Colab only |
| Data | AMZN from 2010-01-01 to today | Last **1000** trading days of a 6-year download. Today's unfinished candle is left out. |
| Input window | 1 day, or 5 days | **128 days** |
| Input scaling | Raw OHLCV values | **Relative to the last day**: `log(price / last Close)` and `log(volume / last Volume)`, then a z-score using training-set statistics only |
| Target | Tomorrow's Close, or tomorrow's Close return | **All 5 of tomorrow's features** (O, H, L, C, V), scaled the same way as the inputs |
| Model | 100-tree forest | 4-layer Transformer encoder, 1,807,493 parameters |
| Validation | `TimeSeriesSplit(5, gap=1)` on the training 80% | One fixed train/val/test split, then a separate `TimeSeriesSplit(5, gap=1)` run with a held-out final test |
| Outside data | QQQ, SPY, NVDA in Experiment 4 | None. AMZN only. |

Because inputs are now measured relative to the last day, the problem of raw prices sitting outside the training range goes away for the inputs too, not only for the target.

### Notebook layout

The notebook has 5 cells. Cell 3 uses functions defined in cell 2, so run them in order.

| Cell | Contents |
|---|---|
| 0 | "Open in Colab" badge |
| 1 | `pip install -U pandas numpy matplotlib seaborn yfinance`. PyTorch and scikit-learn are already installed in Colab and are not listed. |
| 2 | Full pipeline with **one fixed split**: train, validate, test, plot, and predict the next trading day |
| 3 | **Time-series cross-validation**: 5 folds plus a final test on the last 200 days |
| 4 | Empty |

### Cell 2: the model and the fixed-split run

**Settings**

```
BLOCK_SIZE = 128   days in each input window
D_MODEL    = 192   embedding size
N_HEAD     = 6     attention heads (32 dimensions each)
N_LAYER    = 4     Transformer blocks
BATCH_SIZE = 32,  EPOCHS = 40,  LR = 3e-4
```

**Pipeline**

1. **`get_data()`** downloads AMZN daily candles with `auto_adjust=True`. It stops with an error unless there are at least 1000 rows and every value is positive, since the log step needs positive numbers.
2. **`encode_window()`** applies the anchor-based normalization. The anchor is the last day of the window. Open, High, Low and Close are divided by that day's Close, Volume is divided by that day's Volume, and then the log is taken.
3. **`create_windows()`** builds a sliding window: the previous 128 days are the input and the next day is the target. 1000 days give 872 samples of shape `(128, 5)`.
4. **`create_model()`** builds a `ModuleDict` with these parts:
   - `Linear(5 → 192)` input embedding, plus a trainable positional embedding
   - 4 × `TransformerEncoderLayer`: pre-norm (`norm_first=True`), GELU, dropout 0.1, feed-forward size 768
   - A final `LayerNorm`
   - A head `Linear(384 → 5)`. It reads the **last day's vector joined with the mean over all 128 days**.
5. **`local_mask()`** limits attention so that each day sees only itself and the day on each side, a 3-day neighbourhood. After 4 layers, the last day's vector carries information from about 9 days. The mean pooling in the head still covers the whole 128-day window.
6. **Training** uses AdamW (`weight_decay=0.01`), MSE loss and gradient clipping at 1.0. Batches stay in time order (`shuffle=False`). The weights with the best validation loss are kept, and training stops after 8 epochs without improvement.
7. **Back to prices**: `predicted = anchor * exp(prediction * std + mean)`.
8. **`evaluate()`** prints, for each feature, MAE, RMSE, R², MAPE, directional accuracy and naive MAE. It then prints Close-return MAE and R², the zero-return baseline, and Always UP / Always DOWN.
9. It writes `predictions.csv`, plots actual vs. predicted vs. naive Close, and predicts the **next trading day**.

**Split:** 572 train / 100 validation / 200 test samples, in time order.

**Result** (test set, the last 200 days; training stopped at epoch 15, with the best validation loss at epoch 7):

| Feature | MAE | R² | Direction % | Naive MAE |
|---|---|---|---|---|
| Open | 2.52 | 0.965 | 78.5 | 4.23 |
| High | 3.39 | 0.947 | 68.0 | 3.88 |
| Low | 3.29 | 0.949 | 63.5 | 3.78 |
| **Close** | **3.98** | **0.930** | **58.0** | **4.05** |
| Volume | 1.05e7 | 0.218 | 66.5 | 1.23e7 |

- Close-return MAE is 1.629 pp. Always predicting a 0% return gives 1.655 pp, so the model is about 0.03 pp better.
- Close-return R² is 0.015.
- Close direction is 58.0%, against 49.5% for Always UP and 50.5% for Always DOWN.
- Next-day prediction: Close ≈ **$254.41**. Open is $254.11, High $256.53, Low $251.51, and Volume 33.4 M.

### Cell 3: cross-validation run

- **`fit_and_predict()`** trains a new model for each fold, seeded with `torch.manual_seed(42)`. The last 15% of the past data is used for validation and early stopping. Training statistics come from the training part only, and `assert` checks confirm that train comes before validation and validation comes before test.
- **`close_metrics()`** collects the Close metrics for each fold: price MAE, RMSE, R², MAPE, directional accuracy, return MAE, RMSE and R², and the naive, zero-return and Always UP/DOWN baselines.
- `TimeSeriesSplit(n_splits=5, gap=1)` runs on the first 672 samples. The **last 200 samples are held out** as a final test, with a 1-sample gap before them.
- Outputs: `cv_metrics.csv`, `final_metrics.csv`, `predictions.csv`, and a plot titled "Amazon Transformer - Final Test".

**Cross-validation result for Close (mean ± std over 5 folds; test periods from 2023-11-16 to 2026-02-11):**

| Metric | Model | Baseline |
|---|---|---|
| Price MAE | 2.87 ± 0.63 | Naive: 2.79 |
| Return MAE (pp) | 1.438 ± 0.187 | Zero return: 1.395 |
| Return R² | −0.098 ± 0.194 | — |
| Directional accuracy | **50.2% ± 2.3** | Always UP: **52.1%** |

**Final test (last 200 days):** Close MAE 3.98 against a naive MAE of 4.05. Return MAE 1.628 pp against 1.655 pp. Return R² 0.011. Direction **57.0%** against 49.5% for Always UP. These are almost the same as the cell 2 numbers.

### What the results mean

1. **Across the 5 folds, the model does not beat the simple baselines on Close.** It loses to the naive price on MAE, loses to the zero-return guess on return MAE, and has lower directional accuracy than Always UP (50.2% vs. 52.1%). Its average return R² is below zero.
2. **The 57–58% direction on the final 200 days is a single period.** The 5 folds do not show the same result, so it may not hold up. Treat it as unproven.
3. **The high price R² (0.93) comes from the one-step-ahead setup.** Each prediction starts from yesterday's real close, so even "no change" would score well. This is the same issue described for the Random Forest in the README.
4. **The Open direction of about 78–85% is mostly a quirk of the baseline.** Tomorrow's Open is usually close to today's Close, and the model knows today's Close because it is the anchor. The naive baseline uses *today's Open* instead. So Open, and to a smaller degree High and Low, look strong without showing real forecasting ability.

### Problems found in the notebook

- **Mislabelled summary lines in `evaluate()`.** The final `MAE / RMSE / R2 / Directional Accuracy` prints use the values left over from the last loop iteration, which is **Volume**. So "Directional Accuracy: 66.50%" in cell 2 and "68.50%" in cell 3's final test are **Volume**, not Close. Close direction is 58.0% and 57.0%. Do not quote the summary lines in the paper.
- **Wrong comment:** `N_HEAD = 6 # ... 192 / 6 -> 34 head size`. The correct value is 32.
- **No gaps in cell 2's split:** train, validation and test touch each other directly. The last day of one set's target is the last input day of the next set's first window. This does not leak future data, since the value is in the past for the later window. However, it does not match the `gap=1` rule used everywhere else, including cell 3.
- **Fold 1 is very small:** about 95 training windows for a 1.8 M-parameter model. Its validation loss started rising after epoch 12.
- **Both cells write `predictions.csv`.** The second run overwrites the first.
- **The install cell upgrades pandas to 3.x and numpy to 2.5** in Colab. That may change behaviour, and the versions are not pinned.
- Cell 4 is empty. The code comments are in Azerbaijani, as in the earlier report files.

---

## 2026-11-28: `7b8c1e3` "randomforestregresssor"

First version of the repo: four Random Forest experiments on AMZN. The README describes them in detail.

- `getthedata.py`: Yahoo Finance data loader
- `randomforestbaseline.py`: predicts the price and shows the extrapolation problem
- `randomforestreturnprediction.py`: predicts the return instead
- `randomforestSlidingWindow.py`: 5-day window
- `randomforestExternalData.py`: adds QQQ, SPY and NVDA returns
- `randomforestbaselinereport.txt`, `randomforestReturnPredictionbaselinereport.txt`, `extrapolationproblemformula.png`, `returnprediction.png`: notes and figures
- `distributedmanagementrandomforestregressor.py`: empty placeholder
- `__pycache__/getthedata.cpython-311.pyc`: committed by accident

---

## Local files not yet committed

- `README.md`: documents the Random Forest experiments. **It does not mention the Transformer notebook yet.**
- `amazon_data.csv`: output of `python getthedata.py`
- `__pycache__/getthedata.cpython-313.pyc`: Python cache, which should go in `.gitignore`
- `CHANGES.md`: this file
