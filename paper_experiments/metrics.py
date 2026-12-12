"""Return-based metrics and the Diebold-Mariano test (Harvey-Leybourne-Newbold correction)."""
import numpy as np
from scipy import stats


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mse_ratio(y, p):
    """MSE(model) / MSE(zero return). Below 1 = better than the random walk."""
    return float(np.mean((y - p) ** 2) / np.mean(y ** 2))


def directional_accuracy(y, p):
    """Share of days with sign(p) == sign(y).

    Days with y == 0 are excluded (as in the plan). Days with p == 0 exactly are also excluded:
    the model makes no up/down call there (e.g. AutoARIMA choosing white noise without a mean).
    Their share is reported separately by no_call_share(). NaN if every prediction is 0.
    """
    m = (y != 0) & (p != 0)
    if not np.any(m):
        return float('nan')
    return float(np.mean(np.sign(p[m]) == np.sign(y[m])))


def no_call_share(y, p):
    m = y != 0
    return float(np.mean(p[m] == 0))


def majority_da(y):
    m = y != 0
    up = np.mean(y[m] > 0)
    return float(max(up, 1 - up))


def up_share(y):
    m = y != 0
    return float(np.mean(y[m] > 0))


def dm_test(e1, e2, h=1):
    """Diebold-Mariano test with squared-error loss and the HLN small-sample correction.

    e1, e2: forecast errors of model 1 and model 2 on the same days.
    Returns (statistic, two-sided p-value). Statistic < 0 means model 1 has lower loss.
    """
    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    d = e1 ** 2 - e2 ** 2
    T = len(d)
    dbar = d.mean()
    dc = d - dbar
    gamma0 = np.dot(dc, dc) / T
    var = gamma0 + 2 * sum(np.dot(dc[k:], dc[:-k]) / T for k in range(1, h))
    if var <= 0:
        return float('nan'), float('nan')
    dm = dbar / np.sqrt(var / T)
    hln = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    stat = dm * hln
    p = 2 * stats.t.sf(abs(stat), df=T - 1)
    return float(stat), float(p)
