"""Models shared by all notebooks."""
import torch.nn as nn


class LSTMRegressor(nn.Module):
    """LSTM over a window of sensor readings -> one RUL value (scaled to [0, 1] by RUL_CAP)."""

    def __init__(self, n_features=14, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):                      # x: (batch, window, features)
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)
