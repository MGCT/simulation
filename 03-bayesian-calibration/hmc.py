"""A small Hamiltonian Monte Carlo sampler and convergence diagnostics, in NumPy.

Written for the full-Bayes phase of Project 3 instead of depending on a
probabilistic-programming stack. It is deliberately small enough to read in
one sitting and is tested against targets with known answers
(`validate_mcmc.py`).

Sampler
-------
Static-trajectory HMC (Neal 2011) with a jittered integration time, run for
several chains at once (every array has a leading chain axis, so one
gradient call serves all chains). Warm-up follows the shape of Stan's
windowed adaptation, simplified:

- step size: dual averaging towards a target acceptance rate
  (Hoffman and Gelman 2014, section 3.2), per chain;
- metric: a diagonal inverse mass matrix set to each chain's regularised
  posterior variance from two slow warm-up windows, which makes the
  sampler roughly scale-free.

Diagnostics
-----------
Rank-normalised split R-hat and bulk / tail effective sample size, following
Vehtari, Gelman, Simpson, Carpenter and Buerkner (2021), "Rank-normalization,
folding, and localization: an improved R-hat". The autocorrelation sum uses
Geyer's initial monotone sequence, as Stan and ArviZ do.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import ndtri


# ------------------------------------------------------------------ sampler

@dataclass
class Samples:
    draws: np.ndarray            # (chains, draws, dim), unconstrained parameters
    accept: np.ndarray           # (chains,) mean acceptance probability after warm-up
    step_size: np.ndarray        # (chains,) final step size
    divergent: np.ndarray        # (chains,) number of divergent transitions after warm-up
    n_leapfrog: int              # total leapfrog steps per chain (warm-up + sampling)
    inv_metric: np.ndarray = field(repr=False, default=None)  # (chains, dim)


def leapfrog(logp_grad, x, p, g, eps, inv_m, n_steps):
    """Integrate Hamilton's equations for `n_steps` steps of size `eps`.

    x, p, g, inv_m: (chains, dim); eps: (chains,). Returns (x, p, lp, g)."""
    e = eps[:, None]
    p = p + 0.5 * e * g
    for step in range(n_steps):
        x = x + e * inv_m * p
        lp, g = logp_grad(x)
        if step < n_steps - 1:
            p = p + e * g
    p = p + 0.5 * e * g
    return x, p, lp, g


def _kinetic(p, inv_m):
    return 0.5 * np.sum(p * p * inv_m, axis=1)


class _DualAveraging:
    """Hoffman and Gelman (2014) step-size adaptation, vectorised over chains."""

    def __init__(self, eps0, target, gamma=0.05, t0=10.0, kappa=0.75):
        self.mu = np.log(10.0 * eps0)
        self.target, self.gamma, self.t0, self.kappa = target, gamma, t0, kappa
        self.t = 0
        self.h_bar = np.zeros_like(eps0)
        self.log_eps_bar = np.zeros_like(eps0)
        self.log_eps = np.log(eps0)

    def update(self, accept_prob):
        self.t += 1
        w = 1.0 / (self.t + self.t0)
        self.h_bar = (1 - w) * self.h_bar + w * (self.target - accept_prob)
        self.log_eps = self.mu - np.sqrt(self.t) / self.gamma * self.h_bar
        eta = self.t ** (-self.kappa)
        self.log_eps_bar = eta * self.log_eps + (1 - eta) * self.log_eps_bar
        return np.exp(self.log_eps)

    def final(self):
        return np.exp(self.log_eps_bar)


def sample(logp_grad, x0, n_warmup=600, n_draws=500, seed=0, target_accept=0.8,
           traj_len=1.6, max_steps=64):
    """Run HMC from `x0` (chains, dim).

    `logp_grad(x)` takes (chains, dim) and returns (log density (chains,),
    gradient (chains, dim)). The integration time is drawn uniformly from
    [0.5, 1.5] x `traj_len` every iteration (jitter avoids periodic orbits);
    the number of leapfrog steps is that time over the median step size.
    After the metric is adapted the posterior is roughly unit-scale, and for
    a unit Gaussian an integration time near pi/2 makes successive draws of
    both x and x^2 nearly independent; times near pi return to -x, which
    leaves x^2 (and so the spread of a chain) almost unchanged. Hence the
    default 1.6, jittered to 0.8-2.4.

    Warm-up schedule (fractions of `n_warmup`): first 15% adapt the step size
    only, then two slow windows (25% and 45%) each end by setting the metric
    to the window's regularised variance and restarting step-size adaptation;
    the last 15% adapt the step size only."""
    rng = np.random.default_rng(seed)
    x = np.array(x0, dtype=float)
    n_chains, dim = x.shape
    inv_m = np.ones((n_chains, dim))
    lp, g = logp_grad(x)
    eps = np.full(n_chains, 0.1)
    da = _DualAveraging(eps, target_accept)
    w1 = int(0.15 * n_warmup)
    w2 = w1 + int(0.25 * n_warmup)
    w3 = w2 + int(0.45 * n_warmup)
    window = []
    draws = np.empty((n_chains, n_draws, dim))
    acc_sum = np.zeros(n_chains)
    divergent = np.zeros(n_chains, dtype=int)
    total_steps = 0
    for it in range(n_warmup + n_draws):
        t_int = traj_len * rng.uniform(0.5, 1.5)
        n_steps = int(np.clip(np.ceil(t_int / np.median(eps)), 1, max_steps))
        total_steps += n_steps
        p0 = rng.standard_normal((n_chains, dim)) / np.sqrt(inv_m)
        h0 = -lp + _kinetic(p0, inv_m)
        with np.errstate(over="ignore", invalid="ignore"):
            x1, p1, lp1, g1 = leapfrog(logp_grad, x, p0, g, eps, inv_m, n_steps)
            h1 = -lp1 + _kinetic(p1, inv_m)
            log_ratio = h0 - h1
        bad = ~np.isfinite(log_ratio)
        log_ratio[bad] = -np.inf
        accept_prob = np.exp(np.minimum(0.0, log_ratio))
        take = rng.random(n_chains) < accept_prob
        x[take], lp[take], g[take] = x1[take], lp1[take], g1[take]
        if it < n_warmup:
            eps = da.update(accept_prob)
            if w1 <= it < w3:
                window.append(x.copy())
            if it + 1 in (w2, w3):
                win = np.asarray(window)                      # (iters, chains, dim)
                n = win.shape[0]
                var = win.var(axis=0)
                # Stan's regularisation: shrink towards 1e-3 with weight 5 / (n + 5).
                inv_m = (n / (n + 5.0)) * var + 1e-3 * (5.0 / (n + 5.0))
                window = []
                da = _DualAveraging(eps, target_accept)
            if it + 1 == n_warmup:
                eps = da.final()
        else:
            k = it - n_warmup
            draws[:, k] = x
            acc_sum += accept_prob
            divergent += (bad | (log_ratio < -1000)).astype(int)
    return Samples(draws, acc_sum / n_draws, eps, divergent, total_steps, inv_m)


# -------------------------------------------------------------- diagnostics

def _autocov_fft(x):
    """Autocovariance of each row of x (chains, n), biased estimator."""
    n = x.shape[-1]
    xc = x - x.mean(axis=-1, keepdims=True)
    size = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(xc, n=size, axis=-1)
    acov = np.fft.irfft(f * np.conjugate(f), n=size, axis=-1)[..., :n]
    return acov / n


def ess(chains):
    """Effective sample size of draws (chains, n) using the multi-chain
    autocorrelation estimate and Geyer's initial monotone sequence."""
    chains = np.asarray(chains, dtype=float)
    m, n = chains.shape
    if np.ptp(chains) == 0:
        return float(m * n)
    acov = _autocov_fft(chains)                           # (m, n)
    chain_var = acov[:, 0] * n / (n - 1.0)
    w = chain_var.mean()
    var_plus = w * (n - 1.0) / n
    if m > 1:
        var_plus += chains.mean(axis=1).var(ddof=1)
    rho = 1.0 - (w - acov.mean(axis=0)) / var_plus        # rho_t, t = 0..n-1
    rho[0] = 1.0
    # Sum adjacent pairs while positive (Geyer), then enforce monotone decrease.
    pair = rho[:-1:2] + rho[1::2]
    stop = np.argmax(pair <= 0) if np.any(pair <= 0) else len(pair)
    pair = pair[:stop]
    pair = np.minimum.accumulate(pair)
    tau = -1.0 + 2.0 * pair.sum()
    tau = max(tau, 1.0 / np.log10(m * n))
    return float(m * n / tau)


def _split(chains):
    chains = np.asarray(chains, dtype=float)
    half = chains.shape[1] // 2
    return np.concatenate([chains[:, :half], chains[:, -half:]], axis=0)


def _rank_normal(chains):
    flat = chains.ravel()
    ranks = np.empty(flat.size)
    order = np.argsort(flat, kind="stable")
    ranks[order] = np.arange(1, flat.size + 1)
    # Average ranks for ties.
    _, inv, counts = np.unique(flat, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / counts)[inv]
    z = ndtri((ranks - 0.375) / (flat.size + 0.25))
    return z.reshape(chains.shape)


def _rhat_basic(chains):
    m, n = chains.shape
    w = chains.var(axis=1, ddof=1).mean()
    b = n * chains.mean(axis=1).var(ddof=1)
    if w == 0:
        return 1.0
    var_plus = (n - 1.0) / n * w + b / n
    return float(np.sqrt(var_plus / w))


def rhat(chains):
    """Rank-normalised split R-hat: max of the bulk and folded versions."""
    s = _split(chains)
    bulk = _rhat_basic(_rank_normal(s))
    folded = _rhat_basic(_rank_normal(np.abs(s - np.median(s))))
    return max(bulk, folded)


def ess_bulk(chains):
    return ess(_rank_normal(_split(chains)))


def ess_tail(chains):
    """Minimum ESS of the 5% and 95% quantile indicators."""
    s = _split(chains)
    out = []
    for q in (0.05, 0.95):
        ind = (s <= np.quantile(s, q)).astype(float)
        out.append(ess(ind))
    return min(out)


def summary(draws):
    """Worst-case diagnostics over all dimensions of draws (chains, n, dim)."""
    dim = draws.shape[2]
    r = np.array([rhat(draws[:, :, j]) for j in range(dim)])
    eb = np.array([ess_bulk(draws[:, :, j]) for j in range(dim)])
    et = np.array([ess_tail(draws[:, :, j]) for j in range(dim)])
    return {"rhat_max": float(r.max()), "ess_bulk_min": float(eb.min()),
            "ess_tail_min": float(et.min()), "rhat": r, "ess_bulk": eb, "ess_tail": et}
