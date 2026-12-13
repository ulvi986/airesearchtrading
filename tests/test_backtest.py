import numpy as np
import pandas as pd
import pytest

from paper_experiments.backtest import perf, strategy_returns


def test_long_flat_rule_and_costs():
    dates = pd.bdate_range('2020-01-01', periods=4)
    avg = pd.DataFrame({'model': 'm', 'feature_set': 'B', 'ticker': 'X', 'date': dates,
                        'y_true': np.log([1.01, 0.98, 1.02, 1.00]), 'y_pred': [0.1, -0.1, 0.2, 0.3]})
    r = strategy_returns(avg, cost_bps=10)
    # positions 1,0,1,1 ; trades 1,1,1,0
    np.testing.assert_allclose(r['pos'], [1, 0, 1, 1])
    np.testing.assert_allclose(r['trade'], [1, 1, 1, 0])
    np.testing.assert_allclose(r['ret'], [0.01 - 0.001, -0.001, 0.02 - 0.001, 0.0], atol=1e-12)


def test_perf_simple():
    r = np.array([0.1, -0.5, 0.2])
    p = perf(r)
    assert p['max_drawdown'] == pytest.approx(-0.5)
