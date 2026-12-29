"""Partial pooling for sparse ordinal ratings, with calibration checks.

An offline, learning-scale version of the Project 3 design. Everything runs
on a SIMULATED panel with known ground truth, so each estimate can be checked
against the value that generated the data.

Data model (crossed effects, ordered logit):

    eta     = alpha_respondent + beta_context
    P(Y<=k) = logistic(cut_k - eta),  k = 1..4  (five ordered categories)

Three estimators for a respondent's rating in a context they did not rate:

- complete pooling: ignore who is answering (alpha = 0), fit cutpoints and
  context effects by maximum likelihood.
- no pooling: estimate each alpha_i from that person's own ratings only
  (maximum likelihood on a grid; plug the point estimate in).
- partial pooling: alpha_i ~ Normal(0, sigma). Cutpoints, context effects
  and sigma are fitted by maximising the marginal likelihood with alpha
  integrated out on a grid (empirical Bayes). Each person's alpha then has a
  full grid posterior, and predictions average over it.

Empirical Bayes ignores uncertainty in the global parameters (cutpoints,
context effects, sigma). With hundreds of respondents that uncertainty is
small next to the per-person uncertainty, but this is not full Bayes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

K = 5  # categories 0..4 (printed as 1..5)
GRID = np.linspace(-6.0, 6.0, 161)


# ----------------------------------------------------------------- simulation

@dataclass
class Panel:
    resp: np.ndarray      # respondent index per rating
    ctx: np.ndarray       # context index per rating
    y: np.ndarray         # category 0..4
    alpha: np.ndarray     # true respondent effects
    beta: np.ndarray      # true context effects (sum to zero)
    cut: np.ndarray       # true cutpoints
    sigma: float
    n_resp: int
    n_ctx: int


def simulate_panel(n_resp=500, n_ctx=15, sigma=1.2, beta_sd=0.7, mean_obs=5.0,
                   max_obs=30, seed=0):
    """Sparse crossed panel: each respondent rates 1 + Geometric extra
    contexts (median about 4), drawn without replacement."""
    rng = np.random.default_rng(seed)
    alpha = rng.normal(0, sigma, n_resp)
    beta = rng.normal(0, beta_sd, n_ctx)
    beta -= beta.mean()
    cut = np.array([-2.2, -0.8, 0.6, 2.0])
    p_stop = 1.0 / mean_obs
    resp, ctx = [], []
    for i in range(n_resp):
        n = min(1 + rng.geometric(p_stop) - 1, max_obs, n_ctx * 2)
        cs = rng.choice(n_ctx, size=n, replace=n > n_ctx)
        resp.extend([i] * n)
        ctx.extend(cs)
    resp, ctx = np.array(resp), np.array(ctx)
    probs = category_probs(alpha[resp] + beta[ctx], cut)
    u = rng.random(len(resp))
    y = (u[:, None] > np.cumsum(probs, axis=1)[:, :-1]).sum(axis=1)
    return Panel(resp, ctx, y, alpha, beta, cut, sigma, n_resp, n_ctx)


# ------------------------------------------------------------ ordered logit

def category_probs(eta, cut):
    """eta: (...,) -> (..., K) category probabilities."""
    eta = np.asarray(eta, dtype=float)
    cdf = expit(cut - eta[..., None])                       # (..., K-1)
    lower = np.concatenate([np.zeros(eta.shape + (1,)), cdf], axis=-1)
    upper = np.concatenate([cdf, np.ones(eta.shape + (1,))], axis=-1)
    return np.clip(upper - lower, 1e-12, 1.0)


def _unpack(theta, n_ctx):
    cut = theta[0] + np.concatenate([[0.0], np.cumsum(np.exp(theta[1:K - 1]))])
    b_free = theta[K - 1:K - 1 + n_ctx - 1]
    beta = np.concatenate([b_free, [-b_free.sum()]])
    rest = theta[K - 1 + n_ctx - 1:]
    return cut, beta, rest


def _theta0(n_ctx, with_sigma):
    t = np.concatenate([[-1.5], np.log([1.0, 1.0, 1.0]), np.zeros(n_ctx - 1)])
    return np.concatenate([t, [0.0]]) if with_sigma else t


@dataclass
class Fit:
    kind: str
    cut: np.ndarray
    beta: np.ndarray
    sigma: float | None = None
    post: np.ndarray | None = None      # (n_resp, len(GRID)) posterior weights
    alpha_hat: np.ndarray | None = None  # point estimates (no pooling)

    def predict(self, resp, ctx):
        """Predictive category probabilities, shape (n, K)."""
        if self.kind == "complete":
            return category_probs(self.beta[ctx], self.cut)
        if self.kind == "none":
            return category_probs(self.alpha_hat[resp] + self.beta[ctx], self.cut)
        # partial: average over each respondent's grid posterior
        p_grid = category_probs(GRID[None, :] + self.beta[ctx][:, None], self.cut)
        return np.einsum("ng,ngk->nk", self.post[resp], p_grid)


def fit_complete(resp, ctx, y, n_ctx):
    def nll(theta):
        cut, beta, _ = _unpack(theta, n_ctx)
        return -np.log(category_probs(beta[ctx], cut)[np.arange(len(y)), y]).sum()
    res = minimize(nll, _theta0(n_ctx, False), method="L-BFGS-B")
    cut, beta, _ = _unpack(res.x, n_ctx)
    return Fit("complete", cut, beta)


def _grid_loglik(resp, ctx, y, cut, beta, n_resp):
    """(n_resp, G): log-likelihood of each respondent's ratings at each grid alpha."""
    p = category_probs(GRID[None, :] + beta[ctx][:, None], cut)   # (n, G, K)
    ll_obs = np.log(p[np.arange(len(y)), :, y])                     # (n, G)
    out = np.zeros((n_resp, len(GRID)))
    np.add.at(out, resp, ll_obs)
    return out


def fit_partial(resp, ctx, y, n_resp, n_ctx):
    def log_prior(sigma):
        lw = -0.5 * (GRID / sigma) ** 2
        return lw - logsumexp(lw)

    def nll(theta):
        cut, beta, rest = _unpack(theta, n_ctx)
        sigma = np.exp(rest[0])
        ll = _grid_loglik(resp, ctx, y, cut, beta, n_resp)
        return -logsumexp(ll + log_prior(sigma)[None, :], axis=1).sum()

    res = minimize(nll, _theta0(n_ctx, True), method="L-BFGS-B")
    cut, beta, rest = _unpack(res.x, n_ctx)
    sigma = float(np.exp(rest[0]))
    lp = _grid_loglik(resp, ctx, y, cut, beta, n_resp) + log_prior(sigma)[None, :]
    post = np.exp(lp - logsumexp(lp, axis=1, keepdims=True))
    return Fit("partial", cut, beta, sigma=sigma, post=post)


def fit_none(resp, ctx, y, n_resp, partial: Fit):
    """No pooling: per-respondent grid MLE, using the partial-pooling fit's
    cutpoints and context effects so only the alpha estimator differs.
    Respondents with no ratings get alpha = 0; all-extreme raters hit the
    grid edge (+/- 6), the finite stand-in for an infinite MLE."""
    ll = _grid_loglik(resp, ctx, y, partial.cut, partial.beta, n_resp)
    alpha_hat = GRID[np.argmax(ll, axis=1)]
    rated = np.bincount(resp, minlength=n_resp) > 0
    alpha_hat[~rated] = 0.0
    return Fit("none", partial.cut, partial.beta, alpha_hat=alpha_hat)


# ------------------------------------------------------------------- scoring

def rps(probs, y):
    """Ranked probability score (lower is better), mean over ratings.
    Normalised by K-1 so it lies in [0, 1]."""
    cdf = np.cumsum(probs, axis=1)[:, :-1]
    obs = (np.arange(K - 1)[None, :] >= y[:, None]).astype(float)
    return float(np.mean(np.sum((cdf - obs) ** 2, axis=1) / (K - 1)))


def log_score(probs, y):
    return float(-np.mean(np.log(probs[np.arange(len(y)), y])))


def expected_coverage(probs, y, level):
    """Coverage of randomised highest-probability prediction sets.

    Categories are added in order of probability until the set holds `level`
    mass; the boundary category is included with exactly the probability
    needed to reach `level`. Under a calibrated model the expected coverage
    then equals `level` exactly, so no discreteness slack hides miscalibration.
    Returns (mean coverage, mean expected set size)."""
    order = np.argsort(-probs, axis=1, kind="stable")
    sorted_p = np.take_along_axis(probs, order, axis=1)
    before = np.cumsum(sorted_p, axis=1) - sorted_p
    include = np.clip((level - before) / sorted_p, 0.0, 1.0)  # inclusion prob per rank
    rank_of_y = np.argmax(order == y[:, None], axis=1)
    cov = include[np.arange(len(y)), rank_of_y]
    return float(cov.mean()), float(include.sum(axis=1).mean())


def conformal_sets(cal_probs, cal_y, test_probs, test_y, level):
    """Split conformal with score 1 - p(true category). Finite-sample marginal
    coverage >= level if calibration and test ratings are exchangeable.
    Returns (coverage, mean set size)."""
    scores = 1.0 - cal_probs[np.arange(len(cal_y)), cal_y]
    n = len(scores)
    q_level = min(1.0, np.ceil((n + 1) * level) / n)
    q = np.quantile(scores, q_level, method="higher")
    sets = (1.0 - test_probs) <= q
    covered = sets[np.arange(len(test_y)), test_y]
    return float(covered.mean()), float(sets.sum(axis=1).mean())


# -------------------------------------------------------------- experiment

def split(panel: Panel, n_cold=80, seed=0):
    """Hold out every rating of `n_cold` respondents (cold start) and the
    last rating of each other respondent with at least two ratings. Held-out
    ratings are split by respondent parity into conformal-calibration and
    evaluation halves."""
    rng = np.random.default_rng(seed + 1)
    cold = rng.choice(panel.n_resp, size=n_cold, replace=False)
    is_cold = np.isin(panel.resp, cold)
    held = is_cold.copy()
    last = {}
    for idx, r in enumerate(panel.resp):
        last[r] = idx
    counts = np.bincount(panel.resp, minlength=panel.n_resp)
    for r, idx in last.items():
        if counts[r] >= 2 and not is_cold[idx]:
            held[idx] = True
    train = ~held
    calib = held & (panel.resp % 2 == 0)
    evaluate = held & (panel.resp % 2 == 1)
    return train, calib, evaluate


def run(seed=0, n_resp=500, n_ctx=15):
    """Fit all three estimators on one simulated panel and score them."""
    panel = simulate_panel(n_resp=n_resp, n_ctx=n_ctx, seed=seed)
    train, calib, evaluate = split(panel, seed=seed)
    r, c, y = panel.resp[train], panel.ctx[train], panel.y[train]
    partial = fit_partial(r, c, y, panel.n_resp, panel.n_ctx)
    fits = {"complete": fit_complete(r, c, y, panel.n_ctx),
            "none": fit_none(r, c, y, panel.n_resp, partial),
            "partial": partial}
    n_train = np.bincount(r, minlength=panel.n_resp)
    return panel, fits, train, calib, evaluate, n_train
