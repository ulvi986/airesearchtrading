"""Model registry. Each model returns, per walk-forward block, predictions for the test days
plus fit and predict seconds."""
import time
from dataclasses import dataclass

import numpy as np


@dataclass
class BlockResult:
    block: int
    pred: np.ndarray
    fit_s: float
    pred_s: float


class Model:
    name = 'base'
    uses_gpu = False

    def predict_block(self, td, block, feature_set, seed):
        raise NotImplementedError

    def run_ticker(self, td, blocks, feature_set, seed):
        return [self.predict_block(td, b, feature_set, seed) for b in blocks]


def timer(sync_cuda=False):
    if sync_cuda:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    return time.perf_counter()


def get_model(name):
    if name in ('zero', 'hist_mean'):
        from .baselines import HistMean, Zero
        return {'zero': Zero, 'hist_mean': HistMean}[name]()
    if name == 'arima':
        from .arima import Arima
        return Arima()
    if name in ('rf_gpu', 'rf_cpu', 'xgb'):
        from .trees import RFCPU, RFGPU, XGB
        return {'rf_gpu': RFGPU, 'rf_cpu': RFCPU, 'xgb': XGB}[name]()
    if name in ('lstm', 'transformer'):
        from .deep import DeepModel
        return DeepModel(name)
    if name == 'timesfm':
        from .timesfm_model import TimesFM
        return TimesFM()
    raise KeyError(name)
