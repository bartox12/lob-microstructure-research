"""Small statistics helpers."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, lags: int) -> tuple[float, float]:
    """Test of equal mean loss with Newey-West variance. t < 0: model a has lower loss."""
    d = loss_a - loss_b
    n = len(d)
    u = d - d.mean()
    var = u @ u / n
    for k in range(1, lags + 1):
        var += 2 * (1 - k / (lags + 1)) * (u[k:] @ u[:-k]) / n
    t = d.mean() / np.sqrt(var / n)
    return float(t), float(2 * norm.sf(abs(t)))


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
