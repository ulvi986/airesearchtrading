"""Checks that must pass before any model is run: leakage, splits, scalers, metrics."""
import numpy as np
import pandas as pd
import pytest

from paper_experiments import config as C
from paper_experiments import metrics as M
from paper_experiments.features import TickerData, base_series, tabular_features
from paper_experiments.scaling import fit_sequence_scaler
from paper_experiments.splits import walk_forward_blocks


def synthetic_frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range('2015-01-01', periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    f = pd.DataFrame({
        'open': close * (1 + rng.normal(0, 0.005, n)), 'high': close * 1.01, 'low': close * 0.99,
        'close': close, 'volume': rng.integers(1_000_000, 5_000_000, n).astype(float),
        'market_close': 3000 * np.exp(np.cumsum(rng.normal(0, 0.01, n))),
        'vix_close': 20 * np.exp(np.cumsum(rng.normal(0, 0.05, n))),
    }, index=idx)
    return f


# ---------------- leakage ----------------
@pytest.mark.parametrize('t', [150, 250, 398])
def test_features_do_not_use_future_data(t):
    f = synthetic_frame()
    base = tabular_features(base_series(f), 'B')
    g = f.copy()
    g.iloc[t + 1:, :] = g.iloc[t + 1:, :] * 3.7 + 1.0  # change everything after day t
    changed = tabular_features(base_series(g), 'B')
    pd.testing.assert_series_equal(base.iloc[t], changed.iloc[t])
    # sequence inputs of day t also unchanged
    s1, s2 = base_series(f), base_series(g)
    cols = ['ret', 'dvol', 'mkt_ret', 'vix_chg']
    pd.testing.assert_series_equal(s1[cols].iloc[t], s2[cols].iloc[t])


def test_target_is_next_day_log_return():
    f = synthetic_frame()
    s = base_series(f)
    t = 100
    assert s['target'].iloc[t] == pytest.approx(np.log(f['close'].iloc[t + 1] / f['close'].iloc[t]))


def test_vix_has_extra_lag():
    f = synthetic_frame()
    s = base_series(f)
    t = 200
    assert s['vix_chg'].iloc[t] == pytest.approx(np.log(f['vix_close'].iloc[t - 1] / f['vix_close'].iloc[t - 2]))
    g = f.copy()
    g.iloc[t:, g.columns.get_loc('vix_close')] *= 2  # VIX of day t itself must not matter
    assert base_series(g)['vix_chg'].iloc[t] == pytest.approx(s['vix_chg'].iloc[t])


# ---------------- splits ----------------
def test_blocks_ordered_non_overlapping_and_causal():
    n = 3370
    blocks = walk_forward_blocks(n)
    assert blocks[0].train_end == C.FIRST_TRAIN_DAYS
    prev_end = blocks[0].test_start
    for b in blocks:
        assert b.train_start == 0
        assert b.fit_end == b.train_end - C.VAL_DAYS
        assert b.train_end == b.test_start            # training ends before testing starts
        assert b.test_start == prev_end               # consecutive, no overlap, no hole
        assert b.test_end - b.test_start <= C.BLOCK_DAYS
        prev_end = b.test_end
    assert blocks[-1].test_end == n
    covered = sum(b.test_end - b.test_start for b in blocks)
    assert covered == n - C.FIRST_TRAIN_DAYS


# ---------------- scalers ----------------
def test_sequence_scaler_uses_training_window_only():
    f = synthetic_frame(n=1800)
    td = TickerData('X', f)
    fit_end = 1000
    cols = [0, 1, 2, 3]
    sc1 = fit_sequence_scaler(td, fit_end, cols)
    last_pos = td.pos[fit_end - 1]
    td.seq_values[last_pos + 1:] = 999.0  # future rows changed
    sc2 = fit_sequence_scaler(td, fit_end, cols)
    np.testing.assert_allclose(sc1.mean, sc2.mean)
    np.testing.assert_allclose(sc1.std, sc2.std)


# ---------------- metrics ----------------
def test_metrics_hand_computed():
    y = np.array([0.01, -0.02, 0.03, 0.0, -0.01])
    p = np.array([0.02, 0.01, 0.01, 0.01, -0.02])
    assert M.mae(y, p) == pytest.approx((0.01 + 0.03 + 0.02 + 0.01 + 0.01) / 5)
    assert M.rmse(y, p) == pytest.approx(np.sqrt((1e-4 + 9e-4 + 4e-4 + 1e-4 + 1e-4) / 5))
    assert M.mse_ratio(y, p) == pytest.approx((16e-4 / 5) / ((1e-4 + 4e-4 + 9e-4 + 0 + 1e-4) / 5))
    assert M.mse_ratio(y, np.zeros_like(y)) == 1.0
    # y == 0 excluded: signs (+,-,+,-) vs (+,+,+,-) -> 3 of 4
    assert M.directional_accuracy(y, p) == pytest.approx(0.75)
    assert np.isnan(M.directional_accuracy(y, np.zeros_like(y)))
    # a zero prediction is no call: excluded from DA, counted in no_call_share
    p0 = np.array([0.02, 0.0, 0.01, 0.01, -0.02])   # day 2 no call -> 3 of 3 correct
    assert M.directional_accuracy(y, p0) == pytest.approx(1.0)
    assert M.no_call_share(y, p0) == pytest.approx(0.25)
    assert M.majority_da(y) == pytest.approx(0.5)
    assert M.majority_da(np.array([0.1, 0.2, -0.1])) == pytest.approx(2 / 3)


def test_dm_known_example():
    e1 = np.array([1.0, 2.0, 1.0, 2.0])
    e2 = np.array([2.0, 2.0, 2.0, 1.0])
    # d = e1^2 - e2^2 = [-3, 0, -3, 3]; mean -0.75; var (population) = mean((d+0.75)^2) = 6.1875
    # DM = -0.75 / sqrt(6.1875/4) = -0.6030; HLN factor (h=1) = sqrt((4+1-2)/4) = 0.8660
    stat, p = M.dm_test(e1, e2)
    assert stat == pytest.approx(-0.75 / np.sqrt(6.1875 / 4) * np.sqrt(3 / 4), rel=1e-9)
    from scipy import stats
    assert p == pytest.approx(2 * stats.t.sf(abs(stat), df=3), rel=1e-9)
    # symmetric
    stat2, p2 = M.dm_test(e2, e1)
    assert stat2 == pytest.approx(-stat) and p2 == pytest.approx(p)


def test_dm_detects_clearly_better_model():
    rng = np.random.default_rng(1)
    y = rng.normal(0, 1, 2000)
    good = y - (y + rng.normal(0, 0.3, 2000))   # error of a good model
    bad = y - rng.normal(0, 1, 2000)            # error of a noisy model
    stat, p = M.dm_test(good, bad)
    assert stat < 0 and p < 1e-6
