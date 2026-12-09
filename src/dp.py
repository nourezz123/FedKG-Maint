"""Differentially private federated learning: DP-SGD inside every client (record-level privacy).

Each local step: Poisson-sample a batch, compute PER-SAMPLE gradients, clip each to norm `clip`,
sum, add Gaussian noise N(0, (sigma*clip)^2), divide by the expected batch size, then take an optimizer step.
The server only ever sees noisy local models, so averaging them is post-processing.
"""
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap

from .fl import model_size_mb, state_to_cpu, weighted_average
from .metrics import rmse
from .privacy import compute_epsilon
from .train import predict, set_seed


class PureLSTMRegressor(nn.Module):
    """Same architecture and size as LSTMRegressor (2-layer LSTM + small head), written with Linear layers
    instead of cuDNN so per-sample gradients can be computed with torch.func.vmap. No dropout (DP noise regularizes)."""

    def __init__(self, n_features=14, hidden=64, layers=2):
        super().__init__()
        self.hidden = hidden
        self.ih = nn.ModuleList([nn.Linear(n_features if l == 0 else hidden, 4 * hidden) for l in range(layers)])
        self.hh = nn.ModuleList([nn.Linear(hidden, 4 * hidden) for _ in range(layers)])
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))
        k = 1.0 / hidden ** 0.5                                   # same init range as nn.LSTM
        for m in list(self.ih) + list(self.hh):
            nn.init.uniform_(m.weight, -k, k)
            nn.init.uniform_(m.bias, -k, k)

    def forward(self, x):                                         # x: (batch, window, features)
        B, T, _ = x.shape
        h = [torch.zeros(B, self.hidden, device=x.device, dtype=x.dtype) for _ in self.ih]
        c = [torch.zeros(B, self.hidden, device=x.device, dtype=x.dtype) for _ in self.ih]
        for t in range(T):
            inp = x[:, t]
            for l in range(len(self.ih)):
                gates = self.ih[l](inp) + self.hh[l](h[l])
                i, f, g, o = gates.chunk(4, dim=-1)
                c[l] = torch.sigmoid(f) * c[l] + torch.sigmoid(i) * torch.tanh(g)
                h[l] = torch.sigmoid(o) * torch.tanh(c[l])
                inp = h[l]
        return self.head(inp).squeeze(-1)


def per_sample_grads(model, xb, yb):
    """dict name -> tensor (batch, *param_shape): gradient of the MSE loss for every sample separately."""
    params = {k: v.detach() for k, v in model.named_parameters()}

    def loss_fn(p, x, y):
        pred = functional_call(model, p, (x.unsqueeze(0),))
        return F.mse_loss(pred, y.unsqueeze(0))

    return vmap(grad(loss_fn), in_dims=(None, 0, 0))(params, xb, yb)


def clipped_grad_sum(model, xb, yb, clip):
    """Sum over the batch of per-sample gradients, each clipped to L2 norm <= clip."""
    if xb.shape[0] == 0:
        return {k: torch.zeros_like(p) for k, p in model.named_parameters()}, torch.zeros(0, device=xb.device)
    g = per_sample_grads(model, xb, yb)
    norms = torch.sqrt(sum(v.flatten(1).pow(2).sum(1) for v in g.values()))
    scale = (clip / (norms + 1e-6)).clamp(max=1.0)               # clip = inf -> no clipping
    out = {}
    for name, v in g.items():
        out[name] = (v * scale.view(-1, *([1] * (v.dim() - 1)))).sum(0)
    return out, norms


def dp_client_update(global_state, model, X, y, q, steps, clip, sigma, lr, device, gen):
    """Local DP-SGD on one client. X, y are tensors already on `device` (y scaled to [0, 1])."""
    model.load_state_dict(global_state)
    model.to(device)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = X.shape[0]
    expected_bs = q * n
    for _ in range(steps):
        idx = (torch.rand(n, device=device, generator=gen) < q).nonzero(as_tuple=True)[0]   # Poisson sampling
        summed, _ = clipped_grad_sum(model, X[idx], y[idx], clip)
        for name, p in model.named_parameters():
            gs = summed[name]
            if sigma > 0:
                gs = gs + sigma * clip * torch.randn(gs.shape, device=device, generator=gen)
            p.grad = gs / expected_bs
        opt.step()
    return state_to_cpu(model)


def run_dp_federated(model_fn, client_train, client_val, rul_cap, device, seed,
                     rounds=30, local_epochs=1, lr=1e-3, batch_size=256,
                     clip=1.0, sigma=1.0, delta=1e-5, verbose=True):
    """Federated averaging where every client trains with DP-SGD.

    A FIXED number of rounds is used and the final model is returned (no selection on private validation data),
    so the privacy accounting stays valid. Validation RMSE is only logged for the convergence plot.
    Returns the final global state, per-round history and the epsilon of every client.
    """
    set_seed(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    global_model = model_fn().to(device)
    local_model = model_fn().to(device)
    global_state = state_to_cpu(global_model)
    names = list(client_train)

    tens = {n: (torch.as_tensor(client_train[n][0], dtype=torch.float32, device=device),
                torch.as_tensor(np.asarray(client_train[n][1]) / rul_cap, dtype=torch.float32, device=device))
            for n in names}
    n_samples = {n: len(client_train[n][0]) for n in names}
    q = {n: min(1.0, batch_size / n_samples[n]) for n in names}
    steps_per_round = {n: local_epochs * int(round(1.0 / q[n])) for n in names}
    Xv = np.concatenate([client_val[n][0] for n in names])
    yv = np.concatenate([client_val[n][1] for n in names])

    hist, t0 = [], time.time()
    for r in range(1, rounds + 1):
        states = [dp_client_update(global_state, local_model, tens[n][0], tens[n][1], q[n], steps_per_round[n],
                                   clip, sigma, lr, device, gen) for n in names]
        global_state = weighted_average(states, [n_samples[n] for n in names])
        global_model.load_state_dict(global_state)
        val = rmse(yv, predict(global_model, Xv, rul_cap, device))
        hist.append({"round": r, "val_rmse": val})
        if verbose and (r % 5 == 0 or r == 1):
            print(f"  round {r:3d} | val RMSE {val:6.2f} | {time.time() - t0:5.0f}s")

    eps = {n: compute_epsilon(q[n], sigma, rounds * steps_per_round[n], delta) for n in names}
    return {"final_state": global_state, "history": pd.DataFrame(hist), "epsilon": eps,
            "q": q, "steps_per_round": steps_per_round, "train_time_s": time.time() - t0,
            "comm_mb_total": rounds * len(names) * 2 * model_size_mb(global_model)}
