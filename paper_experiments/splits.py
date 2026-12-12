"""Expanding-window walk-forward blocks over sample-day indices."""
from dataclasses import dataclass

from . import config as C


@dataclass(frozen=True)
class Block:
    number: int
    train_start: int  # always 0 (expanding window)
    train_end: int    # exclusive; training window = [0, train_end)
    fit_end: int      # exclusive; fit part = [0, fit_end), validation = [fit_end, train_end)
    test_start: int
    test_end: int     # exclusive

    @property
    def fit(self):
        return slice(self.train_start, self.fit_end)

    @property
    def val(self):
        return slice(self.fit_end, self.train_end)

    @property
    def train(self):
        return slice(self.train_start, self.train_end)

    @property
    def test(self):
        return slice(self.test_start, self.test_end)


def walk_forward_blocks(n_samples, first_train=C.FIRST_TRAIN_DAYS, block=C.BLOCK_DAYS, val=C.VAL_DAYS):
    if n_samples <= first_train:
        raise ValueError('not enough samples for one training window')
    blocks, start, b = [], first_train, 0
    while start < n_samples:
        end = min(start + block, n_samples)
        blocks.append(Block(b, 0, start, start - val, start, end))
        start, b = end, b + 1
    return blocks
