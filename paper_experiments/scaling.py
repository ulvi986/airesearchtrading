"""Scalers fitted on the training part only."""
import numpy as np


class Standardizer:
    def __init__(self, clip=10.0):
        self.clip = clip
        self.mean = None
        self.std = None

    def fit(self, values):
        values = np.asarray(values, float)
        self.mean = np.nanmean(values, axis=0)
        self.std = np.nanstd(values, axis=0) + 1e-8
        return self

    def transform(self, values):
        z = (np.asarray(values, float) - self.mean) / self.std
        return np.clip(z, -self.clip, self.clip) if self.clip else z


def fit_sequence_scaler(td, fit_end, cols):
    """Fit on per-day sequence inputs of calendar days up to the last fit sample day (inclusive)."""
    last_pos = td.pos[fit_end - 1]
    rows = td.seq_values[: last_pos + 1][:, cols]
    return Standardizer().fit(rows)


def fit_target_scaler(y_fit):
    y_fit = np.asarray(y_fit, float)
    return float(np.mean(y_fit)), float(np.std(y_fit) + 1e-8)
