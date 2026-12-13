import numpy as np

from . import BlockResult, Model, timer


class Zero(Model):
    name = 'zero'

    def predict_block(self, td, block, feature_set, seed):
        n = block.test_end - block.test_start
        return BlockResult(block.number, np.zeros(n), 0.0, 0.0)


class HistMean(Model):
    name = 'hist_mean'

    def predict_block(self, td, block, feature_set, seed):
        t0 = timer()
        mu = float(np.mean(td.y[block.train]))
        t1 = timer()
        n = block.test_end - block.test_start
        return BlockResult(block.number, np.full(n, mu), t1 - t0, 0.0)
