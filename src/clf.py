"""Binary failure-prediction utilities (Azure): data loading, training with early stopping, metrics, threshold choice.

The network is the same LSTM as for C-MAPSS; its single output is used as a logit.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from .models import LSTMRegressor as LSTMClassifier          # same network, output = logit
from .train import get_device, set_seed                      # re-exported for the notebooks

__all__ = ["LSTMClassifier", "get_device", "set_seed", "load_config_azure", "load_azure", "make_loader_clf",
           "predict_proba", "train_one_epoch_clf", "fit_clf", "best_f1_threshold", "evaluate_clf"]


def load_config_azure(processed_dir):
    with open(Path(processed_dir) / "config.json") as f:
        return json.load(f)


def load_azure(processed_dir, name):
    z = np.load(Path(processed_dir) / f"{name}.npz")
    return {k: z[k] for k in z.files}


def make_loader_clf(X, y, batch_size, shuffle, seed=0):
    ds = TensorDataset(torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32))
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g if shuffle else None)


@torch.no_grad()
def predict_proba(model, X, device, batch_size=4096):
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.as_tensor(X[i:i + batch_size], dtype=torch.float32, device=device)
        out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out)


def train_one_epoch_clf(model, loader, optimizer, device, pos_weight, prox_mu=0.0, global_params=None):
    """One pass of weighted binary cross-entropy. prox_mu > 0 gives the FedProx local objective."""
    model.train()
    pw = torch.tensor(float(pos_weight), device=device)
    total, n = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(model(xb), yb, pos_weight=pw)
        if prox_mu > 0 and global_params is not None:
            loss = loss + 0.5 * prox_mu * sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), global_params))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item() * len(xb)
        n += len(xb)
    return total / n


def fit_clf(model, train_loader, X_val, y_val, device, pos_weight, epochs=40, lr=1e-3, patience=6, verbose=True):
    """Train with early stopping on validation PR-AUC (average precision). Restores the best weights."""
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, best_epoch, bad, hist = -1.0, None, 0, 0, []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        loss = train_one_epoch_clf(model, train_loader, opt, device, pos_weight)
        val_ap = float(average_precision_score(y_val, predict_proba(model, X_val, device)))
        hist.append({"epoch": ep, "train_loss": loss, "val_pr_auc": val_ap})
        if val_ap > best + 1e-4:
            best, best_epoch, bad = val_ap, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if verbose and (ep % 3 == 0 or ep == 1):
            print(f"  epoch {ep:3d} | loss {loss:.4f} | val PR-AUC {val_ap:.3f} | best {best:.3f} (epoch {best_epoch}) | {time.time() - t0:5.0f}s")
        if bad >= patience:
            if verbose:
                print(f"  early stop at epoch {ep} (best epoch {best_epoch})")
            break
    model.load_state_dict(best_state)
    return pd.DataFrame(hist), best_epoch


def best_f1_threshold(y_true, prob):
    """Probability threshold that maximizes F1 on the given (validation) data."""
    prec, rec, thr = precision_recall_curve(y_true, prob)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    return float(thr[int(np.argmax(f1[:-1]))])


def evaluate_clf(y_true, prob, threshold):
    y, p = np.asarray(y_true).astype(int), np.asarray(prob)
    pred = (p >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"pr_auc": float(average_precision_score(y, p)) if y.sum() > 0 else float("nan"),
            "roc_auc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan"),
            "f1": f1, "precision": precision, "recall": recall, "threshold": float(threshold),
            "positive_rate": float(y.mean()), "n_windows": int(len(y))}
