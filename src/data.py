"""Loading the processed C-MAPSS arrays produced by notebook 03."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


def load_config(processed_dir):
    with open(Path(processed_dir) / "config.json") as f:
        return json.load(f)


def load_factory(processed_dir, fd):
    z = np.load(Path(processed_dir) / f"{fd}.npz")
    return {k: z[k] for k in z.files}


def pool(data, factories, key):
    """Concatenate one array (e.g. 'X_train') from several factories."""
    return np.concatenate([data[fd][key] for fd in factories])


def make_loader(X, y, batch_size, shuffle, rul_cap, seed=0):
    """DataLoader with targets scaled to [0, 1] (y / rul_cap)."""
    ds = TensorDataset(torch.as_tensor(X, dtype=torch.float32),
                       torch.as_tensor(np.asarray(y) / rul_cap, dtype=torch.float32))
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g if shuffle else None)
