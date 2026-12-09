"""Training utilities shared by the baselines (06), federated learning (07) and privacy (09) notebooks."""
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .metrics import rmse


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def predict(model, X, rul_cap, device, batch_size=2048):
    """Predictions in RUL units (cycles), clipped at 0."""
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.as_tensor(X[i:i + batch_size], dtype=torch.float32, device=device)
        out.append(model(xb).cpu().numpy())
    return np.clip(np.concatenate(out) * rul_cap, 0, None)


def train_one_epoch(model, loader, optimizer, device, prox_mu=0.0, global_params=None):
    """One pass over the local data. If prox_mu > 0 this is FedProx's local objective."""
    model.train()
    total, n = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(xb), yb)
        if prox_mu > 0 and global_params is not None:
            prox = sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), global_params))
            loss = loss + 0.5 * prox_mu * prox
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item() * len(xb)
        n += len(xb)
    return total / n


def fit(model, train_loader, X_val, y_val, rul_cap, device, epochs=40, lr=1e-3,
        patience=8, weight_decay=0.0, verbose=True):
    """Train with early stopping on validation RMSE. Restores the best weights. Returns (history_df, best_epoch)."""
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_state, best_epoch, bad, hist = float("inf"), None, 0, 0, []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        loss = train_one_epoch(model, train_loader, opt, device)
        val_rmse = rmse(y_val, predict(model, X_val, rul_cap, device))
        hist.append({"epoch": ep, "train_loss": loss, "val_rmse": val_rmse})
        if val_rmse < best - 1e-4:
            best, best_epoch, bad = val_rmse, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if verbose and (ep % 5 == 0 or ep == 1):
            print(f"  epoch {ep:3d} | loss {loss:.5f} | val RMSE {val_rmse:6.2f} | best {best:6.2f} | {time.time() - t0:5.0f}s")
        if bad >= patience:
            if verbose:
                print(f"  early stop at epoch {ep} (best epoch {best_epoch})")
            break
    model.load_state_dict(best_state)
    return pd.DataFrame(hist), best_epoch
