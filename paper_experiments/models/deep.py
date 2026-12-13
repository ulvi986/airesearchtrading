"""LSTM and Transformer (single target: next-day log return of Close), trained on GPU.

The Transformer keeps the architecture of ResearchWithTransformerAndGPU.ipynb (pre-norm encoder,
local 3-day attention, head on last-day vector + window mean) with one output instead of five.
"""
import copy

import numpy as np
import torch
from torch import nn

from .. import config as C
from ..scaling import fit_sequence_scaler, fit_target_scaler
from . import BlockResult, Model, timer

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


class LSTMNet(nn.Module):
    def __init__(self, n_in, s=C.MODEL_SETTINGS['lstm']):
        super().__init__()
        self.lstm = nn.LSTM(n_in, s['hidden'], num_layers=s['layers'], dropout=s['dropout'], batch_first=True)
        self.head = nn.Linear(s['hidden'], 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


class TransformerNet(nn.Module):
    def __init__(self, n_in, seq_len=C.SEQ_LEN, s=C.MODEL_SETTINGS['transformer']):
        super().__init__()
        d = s['d_model']
        self.embedding = nn.Linear(n_in, d)
        self.position = nn.Embedding(seq_len, d)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=d, nhead=s['heads'], dim_feedforward=s['ff'], dropout=s['dropout'],
                                       activation='gelu', batch_first=True, norm_first=True)
            for _ in range(s['layers'])])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(2 * d, 1)
        i = torch.arange(seq_len)
        self.register_buffer('mask', (i[:, None] - i[None, :]).abs() > 1, persistent=False)  # True = blocked

    def forward(self, x):
        pos = torch.arange(x.size(1), device=x.device)
        h = self.embedding(x) + self.position(pos)
        for blk in self.blocks:
            h = blk(h, src_mask=self.mask)
        h = self.norm(h)
        return self.head(torch.cat([h[:, -1], h.mean(dim=1)], dim=-1)).squeeze(-1)


def make_net(kind, n_in):
    return LSTMNet(n_in) if kind == 'lstm' else TransformerNet(n_in)


def window_index(positions, seq_len=C.SEQ_LEN):
    return positions[:, None] + np.arange(-seq_len + 1, 1)[None, :]


def train_net(kind, seq_scaled, pos_fit, y_fit, pos_val, y_val, seed, device, max_epochs=None, patience=None,
              s=None):
    """Train with AdamW + MSE, early stopping on validation loss, best weights restored."""
    s = s or C.MODEL_SETTINGS[kind]
    max_epochs = max_epochs or s['max_epochs']
    patience = s['patience'] if patience is None else patience
    torch.manual_seed(seed)
    np.random.seed(seed)
    seq = torch.as_tensor(seq_scaled, dtype=torch.float32, device=device)
    widx_fit = torch.as_tensor(window_index(pos_fit), device=device)
    widx_val = torch.as_tensor(window_index(pos_val), device=device) if len(pos_val) else None
    yf = torch.as_tensor(y_fit, dtype=torch.float32, device=device)
    yv = torch.as_tensor(y_val, dtype=torch.float32, device=device) if len(pos_val) else None
    net = make_net(kind, seq.shape[1]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=s['lr'], weight_decay=s['weight_decay'])
    gen = torch.Generator(device='cpu').manual_seed(seed)
    bs = s['batch_size']
    best, best_state, bad, epochs = float('inf'), None, 0, 0
    for epoch in range(max_epochs):
        net.train()
        perm = torch.randperm(len(yf), generator=gen).to(device)
        for k in range(0, len(perm), bs):
            b = perm[k:k + bs]
            loss = nn.functional.mse_loss(net(seq[widx_fit[b]]), yf[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), s['grad_clip'])
            opt.step()
        epochs += 1
        if widx_val is None:
            continue
        net.eval()
        with torch.no_grad():
            vl = sum(nn.functional.mse_loss(net(seq[widx_val[k:k + 1024]]), yv[k:k + 1024], reduction='sum').item()
                     for k in range(0, len(yv), 1024)) / len(yv)
        if vl < best:
            best, bad = vl, 0
            best_state = copy.deepcopy(net.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return net, seq, epochs


@torch.no_grad()
def predict_net(net, seq, positions):
    widx = torch.as_tensor(window_index(positions), device=seq.device)
    return torch.cat([net(seq[widx[k:k + 1024]]) for k in range(0, len(widx), 1024)]).float().cpu().numpy()


class DeepModel(Model):
    uses_gpu = True

    def __init__(self, kind, device=None):
        self.name = kind
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.last_epochs = []

    def predict_block(self, td, block, feature_set, seed):
        cols = td.seq_cols(feature_set)
        sync = self.device.type == 'cuda'
        t0 = timer(sync)
        scaler = fit_sequence_scaler(td, block.fit_end, cols)
        seq_scaled = scaler.transform(td.seq_values[:, cols])
        seq_scaled = np.nan_to_num(seq_scaled)  # NaN only before the first window, never inside one
        mu, sd = fit_target_scaler(td.y[block.fit])
        net, seq, epochs = train_net(self.name, seq_scaled, td.pos[block.fit], (td.y[block.fit] - mu) / sd,
                                     td.pos[block.val], (td.y[block.val] - mu) / sd, seed, self.device)
        t1 = timer(sync)
        p = predict_net(net, seq, td.pos[block.test]) * sd + mu
        t2 = timer(sync)
        self.last_epochs.append(epochs)
        del net, seq
        if sync:
            torch.cuda.empty_cache()
        return BlockResult(block.number, p.astype(float), t1 - t0, t2 - t1)
