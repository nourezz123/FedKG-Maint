"""Privacy accounting for DP-SGD (Poisson-subsampled Gaussian mechanism), Renyi DP with integer orders.

No torch needed. Reference: Mironov, Talwar, Zhang (2019), "Renyi Differential Privacy of the Sampled Gaussian Mechanism".
The RDP -> (epsilon, delta) conversion used here is the classic one (slightly conservative).
"""
import math

import numpy as np
from scipy.special import gammaln, logsumexp


def rdp_subsampled_gaussian(q, sigma, alpha):
    """RDP of one step at integer order alpha >= 2 (sampling rate q, noise multiplier sigma)."""
    if q >= 1.0:
        return alpha / (2.0 * sigma ** 2)
    ks = np.arange(0, alpha + 1)
    log_coef = gammaln(alpha + 1) - gammaln(ks + 1) - gammaln(alpha - ks + 1)
    log_terms = log_coef + ks * np.log(q) + (alpha - ks) * np.log1p(-q) + (ks ** 2 - ks) / (2.0 * sigma ** 2)
    return float(logsumexp(log_terms) / (alpha - 1))


def compute_epsilon(q, sigma, steps, delta=1e-5, orders=range(2, 257)):
    """epsilon after `steps` DP-SGD steps. Returns inf if sigma == 0 (no noise, no guarantee)."""
    if sigma <= 0:
        return float("inf")
    eps = [steps * rdp_subsampled_gaussian(q, sigma, a) + math.log(1.0 / delta) / (a - 1) for a in orders]
    return float(min(eps))
