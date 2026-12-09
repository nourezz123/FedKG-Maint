"""Federated learning utilities (FedAvg / FedProx) shared by notebooks 07, 09 and 12.

Only model weights leave a client. Raw data never does.
"""
import time

import numpy as np
import pandas as pd
import torch

from .data import make_loader
from .metrics import rmse
from .train import predict, set_seed, train_one_epoch


def state_to_cpu(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def weighted_average(states, weights):
    """FedAvg aggregation: average of client weights, weighted by the number of local samples."""
    total = float(sum(weights))
    return {k: sum(s[k].float() * (w / total) for s, w in zip(states, weights)) for k in states[0]}


def model_size_mb(model):
    return sum(p.numel() for p in model.parameters()) * 4 / 1e6      # float32


def client_update(global_state, model, loader, epochs, lr, device, prox_mu=0.0):
    """Local training on one client, starting from the global weights. prox_mu > 0 gives FedProx."""
    model.load_state_dict(global_state)
    model.to(device)
    gparams = [p.detach().clone() for p in model.parameters()] if prox_mu > 0 else None
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        train_one_epoch(model, loader, opt, device, prox_mu=prox_mu, global_params=gparams)
    return state_to_cpu(model)


def run_federated(model_fn, client_train, client_val, rul_cap, device, seed,
                  rounds=60, local_epochs=2, lr=1e-3, batch_size=256, prox_mu=0.0,
                  patience=10, verbose=True):
    """Train one global model with FedAvg (prox_mu = 0) or FedProx (prox_mu > 0).

    client_train: {name: (X, y)}   client_val: {name: (X, y)}  (y in RUL units)
    Every client takes part in every round. The global model is selected on the pooled validation RMSE.
    """
    set_seed(seed)
    global_model = model_fn().to(device)
    local_model = model_fn().to(device)                       # reused by every client in turn
    global_state = state_to_cpu(global_model)
    names = list(client_train)
    loaders = {n: make_loader(*client_train[n], batch_size, True, rul_cap, seed=seed) for n in names}
    n_samples = {n: len(client_train[n][0]) for n in names}
    Xv = np.concatenate([client_val[n][0] for n in names])
    yv = np.concatenate([client_val[n][1] for n in names])

    mb = model_size_mb(global_model)
    best, best_state, best_round, bad, hist = float("inf"), None, 0, 0, []
    t0 = time.time()
    for r in range(1, rounds + 1):
        states = [client_update(global_state, local_model, loaders[n], local_epochs, lr, device, prox_mu) for n in names]
        global_state = weighted_average(states, [n_samples[n] for n in names])

        global_model.load_state_dict(global_state)
        val = rmse(yv, predict(global_model, Xv, rul_cap, device))
        comm = r * len(names) * 2 * mb                        # download + upload per client per round
        hist.append({"round": r, "val_rmse": val, "comm_mb": comm})
        if val < best - 1e-4:
            best, best_round, bad = val, r, 0
            best_state = {k: v.clone() for k, v in global_state.items()}
        else:
            bad += 1
        if verbose and (r % 5 == 0 or r == 1):
            print(f"  round {r:3d} | val RMSE {val:6.2f} | best {best:6.2f} (round {best_round}) | {time.time() - t0:5.0f}s")
        if bad >= patience:
            if verbose:
                print(f"  early stop at round {r} (best round {best_round})")
            break

    hist = pd.DataFrame(hist)
    return {"best_state": best_state, "history": hist, "best_round": best_round, "rounds_run": len(hist),
            "comm_mb_to_best": float(hist.loc[best_round - 1, "comm_mb"]), "comm_mb_total": float(hist["comm_mb"].iloc[-1]),
            "model_mb": mb, "train_time_s": time.time() - t0}
