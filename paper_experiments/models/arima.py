import numpy as np
from statsforecast.models import AutoARIMA

from . import BlockResult, Model, timer


class Arima(Model):
    """AutoARIMA on daily log returns, refit at the start of every block; inside the block the
    fitted model is updated one step at a time with the true returns (no refit)."""
    name = 'arima'

    def predict_block(self, td, block, feature_set, seed):
        start = td.pos[0]
        series = td.returns
        t0 = timer()
        m = AutoARIMA(season_length=1)
        m.fit(series[start: td.pos[block.train_end - 1] + 1])
        t1 = timer()
        preds = [m.forward(y=series[start: td.pos[i] + 1], h=1)['mean'][0]
                 for i in range(block.test_start, block.test_end)]
        t2 = timer()
        return BlockResult(block.number, np.asarray(preds, float), t1 - t0, t2 - t1)
