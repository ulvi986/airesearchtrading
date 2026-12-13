# Paper experiments: task list

Plan from claude.ai, repository `airesearchtrading`, branch `huseyn`. Environment: `.venv`.
Each task is marked `[x]` when finished.

## Step 0: Environment
- [x] 0.1 Create `.venv` with PyTorch (CUDA 12.8), XGBoost, scikit-learn, pandas, pyarrow, yfinance, matplotlib, scipy, pytest
- [x] 0.2 Install statsforecast (ARIMA)
- [x] 0.3 Install TimesFM 3.0.2 and test the 2.5 checkpoint on the GPU

## Step 1: Freeze the data and build the harness
- [x] 1.1 Freeze the data snapshot to `data/snapshot/` (10 tickers + ^GSPC + ^VIX, 2013-01-02 to 2026-12-11) with `metadata.json`
- [x] 1.2 `config.py` with every fixed setting
- [x] 1.3 `data.py` (load snapshot, align to market calendar, dataset summary)
- [x] 1.4 `features.py` (sets A and B, VIX extra one-day lag, target = next-day log return)
- [x] 1.5 `splits.py` (expanding walk-forward, 1,260-day first window, 63-day blocks, 126-day validation; 34 blocks)
- [x] 1.6 `scaling.py` (scalers fitted on the training part only)
- [x] 1.7 `metrics.py` (MAE, RMSE, MSE ratio, DA, majority DA, no-call share, DM with HLN correction)
- [x] 1.8 `runner.py` (resumable part files) and `results.py` (merge to `predictions.parquet`)
- [x] 1.9 Tests: leakage, split, scaler, metric, DM (all passing)

## Step 2: Baselines and ARIMA
- [x] 2.1 Run zero return, historical mean, ARIMA
- [x] 2.2 Check: zero return MSE ratio = 1 exactly; majority DA 50-56% for every ticker
- [x] 2.3 Investigate ARIMA TSLA DA 39%: zero predictions counted as wrong. Fix: exclude no-call days from DA, report no-call share

## Step 3: Random Forest and XGBoost
- [x] 3.1 Run RF CPU (sklearn), sets A and B, seeds 0-2
- [x] 3.2 Run XGBoost (GPU), sets A and B, seeds 0-2
- [x] 3.3 Run RF GPU (XGBoost random-forest mode), sets A and B, seeds 0-2 (last 2 runs finished after a low-memory stop)
- [x] 3.4 Check: RF GPU vs RF CPU DA differ by less than about 1 point on average (result: -0.01 points)
- [x] 3.5 Check: DA close to majority DA (stop if more than 5 points above), MSE ratio close to or above 1 (result: DA 0.5-1.0 points below majority on average, max +2.1; MSE ratio 1.003-1.015)

## Step 4: LSTM and Transformer
- [x] 4.1 `models/deep.py`: Transformer moved from the notebook with a single target; LSTM added
- [x] 4.2 Smoke test on two blocks
- [x] 4.3 Run LSTM, set B, seeds 0-2 (30/30)
- [x] 4.4 Run Transformer, set B, seeds 0-2 (30/30; pipeline hung at exit afterwards, restarted at 07:08)

## Step 5: TimesFM
- [x] 5.1 `models/timesfm_model.py` (zero-shot, context 512, horizon 1)
- [x] 5.2 Run TimesFM on every test day (MSE ratio 1.019; DA 50.5% full, 48.1% foundation window vs majority 52.1% / 51.6%)

## Step 6: Evaluation tables and DM tests
- [x] 6.1 `evaluate.py` (per-ticker metrics, summaries over seeds, DM vs zero, pairwise DM)
- [x] 6.2 Run on the full test period and the foundation window (from 2025-10-01)

## Step 7: Trading backtest
- [x] 7.1 `backtest.py` (long/flat, 0/5/10/20 bps, Sharpe, max drawdown, turnover, buy-and-hold) and tests
- [x] 7.2 Run the backtest on all models

## Step 8: CPU vs GPU benchmark and scaling test
- [x] 8.1 Download S&P 500 snapshot to `data/snapshot_sp500/` (503 tickers, none failed)
- [x] 8.2 Write `benchmark.py` (warm-up + median of 3, fit and predict timed separately, CUDA sync, 28 CPU threads)
- [x] 8.3 Write scaling test (pooled model, N = 10, 50, 100, 250, 500)
- [x] 8.4 Write `environment.json` (GPU, driver, CUDA, CPU, RAM, package versions, git commit)
- [x] 8.5 Run the benchmark (all timings saved; process crashed at exit with 0xC0000409 after saving)
- [x] 8.6 Run the scaling test (N = 10, 50, 100, 248, 496 tickers with data; crashed at exit after saving)

## Step 9: Report script
- [x] 9.1 Write `report.py` (tables T1-T8 as CSV and LaTeX; T8 waits for the benchmark run)
- [x] 9.2 Figures F1-F7 (600 dpi TIFF and PNG; F6-F7 wait for the benchmark and scaling runs)
- [x] 9.3 Run `python -m paper_experiments.report` (T1-T8, F1-F7 created)

## Step 10: Final checks
- [x] 10.1 Run all tests (12 passed)
- [ ] 10.2 Rerun from the snapshot and compare numbers
- [x] 10.3 `pip freeze` to `results/paper/packages.txt`
- [x] 10.4 Tag the commit `v1.0-paper` (code only pushed; tag on bd76fb3)
- [x] 10.5 Hand-off: results/paper/NOTES_FOR_PAPER.md and results_for_paper.zip (9.7 MB, 58 files)

## Step 11 (optional): interface
- [ ] 11.1 Build the interface from `program/specifications.md`
