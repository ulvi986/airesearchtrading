"""TimesFM 2.5 (200M, PyTorch), zero-shot: context = last 512 daily log returns, horizon 1."""
import numpy as np

from .. import config as C
from . import BlockResult, Model, timer

_CACHE = {}


def load_timesfm(device='cuda'):
    key = device
    if key not in _CACHE:
        import torch
        import timesfm
        torch.set_float32_matmul_precision('high')
        s = C.MODEL_SETTINGS['timesfm']
        t0 = timer()
        m = timesfm.TimesFM_2p5_200M_torch.from_pretrained(s['checkpoint'])
        if device == 'cpu':
            m.model.to('cpu')
            m.model.device = torch.device('cpu')
        m.compile(timesfm.ForecastConfig(
            max_context=s['context'], max_horizon=128, normalize_inputs=s['normalize_inputs'],
            use_continuous_quantile_head=True, force_flip_invariance=s['force_flip_invariance'],
            infer_is_positive=s['infer_is_positive'], fix_quantile_crossing=True, per_core_batch_size=256))
        _CACHE[key] = (m, timer() - t0)
    return _CACHE[key]


def contexts(td, sample_idx, ctx=C.MODEL_SETTINGS['timesfm']['context']):
    out = []
    for i in sample_idx:
        p = td.pos[i]
        x = td.returns[max(0, p - ctx + 1): p + 1]
        out.append(x[~np.isnan(x)])
    return out


class TimesFM(Model):
    name, uses_gpu = 'timesfm', True
    device = 'cuda'

    def run_ticker(self, td, blocks, feature_set, seed):
        m, load_s = load_timesfm(self.device)
        results = []
        for b in blocks:
            inputs = contexts(td, range(b.test_start, b.test_end))
            t0 = timer(self.device == 'cuda')
            point, _ = m.forecast(horizon=1, inputs=inputs)
            t1 = timer(self.device == 'cuda')
            results.append(BlockResult(b.number, np.asarray(point[:, 0], float), 0.0, t1 - t0))
        self.load_seconds = load_s
        return results
