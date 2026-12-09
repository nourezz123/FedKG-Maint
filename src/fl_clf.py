"""Federated learning (FedAvg / FedProx) for the Azure failure-prediction task.

Only model weights leave a client. The global model is selected on the pooled validation PR-AUC
(pooling validation predictions is a simulation convenience; a real deployment would aggregate per-client metrics).
"""
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from .clf import make_loader_clf, predict_proba, train_one_epoch_clf
from .fl import model_size_mb, state_to_cpu, weighted_average
from .train import set_seed


def client_update_clf(global_state, model, loader, epochs, lr, device, pos_weight, prox_mu=0.0):
    """Local training of one client from the global weights. prox_mu > 0 gives FedProx."""
    model.load_state_dict(global_state)
    model.to(device)
    gparams = [p.detach().clone() for p in model.parameters()] if prox_mu > 0 else None
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        train_one_epoch_clf(model, loader, opt, device, pos_weight, prox_mu=prox_mu, global_params=gparams)
    return state_to_cpu(model)


def run_federated_clf(model_fn, client_train, client_val, device, seed, pos_weight,
                      rounds=40, local_epochs=2, lr=1e-3, batch_size=512, prox_mu=0.0,
                      patience=6, verbose=True):
    """client_train / client_val: {name: (X, y)}. Every client takes part in every round."""
    set_seed(seed)
    global_model = model_fn().to(device)
    local_model = model_fn().to(device)
    global_state = state_to_cpu(global_model)
    names = list(client_train)
    loaders = {n: make_loader_clf(client_train[n][0], client_train[n][1], batch_size, True, seed=seed) for n in names}
    n_samples = {n: len(client_train[n][0]) for n in names}
    Xv = np.concatenate([client_val[n][0] for n in names])
    yv = np.concatenate([client_val[n][1] for n in names])

    mb = model_size_mb(global_model)
    best, best_state, best_round, bad, hist = -1.0, None, 0, 0, []
    t0 = time.time()
    for r in range(1, rounds + 1):
        states = [client_update_clf(global_state, local_model, loaders[n], local_epochs, lr, device, pos_weight, prox_mu)
                  for n in names]
        global_state = weighted_average(states, [n_samples[n] for n in names])

        global_model.load_state_dict(global_state)
        val_ap = float(average_precision_score(yv, predict_proba(global_model, Xv, device)))
        comm = r * len(names) * 2 * mb                         # download + upload per client per round
        hist.append({"round": r, "val_pr_auc": val_ap, "comm_mb": comm})
        if val_ap > best + 1e-4:
            best, best_round, bad = val_ap, r, 0
            best_state = {k: v.clone() for k, v in global_state.items()}
        else:
            bad += 1
        if verbose and (r % 3 == 0 or r == 1):
            print(f"  round {r:3d} | val PR-AUC {val_ap:.3f} | best {best:.3f} (round {best_round}) | {time.time() - t0:5.0f}s")
        if bad >= patience:
            if verbose:
                print(f"  early stop at round {r} (best round {best_round})")
            break

    hist = pd.DataFrame(hist)
    return {"best_state": best_state, "history": hist, "best_round": best_round, "rounds_run": len(hist),
            "comm_mb_to_best": float(hist.loc[best_round - 1, "comm_mb"]), "comm_mb_total": float(hist["comm_mb"].iloc[-1]),
            "model_mb": mb, "train_time_s": time.time() - t0}
