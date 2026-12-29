"""Full Bayesian hierarchical ordinal model, sampled with `hmc.py`.

Same likelihood as `pooling.py` (ordered logit on eta = alpha_person +
beta_context with four cutpoints), but every global parameter gets a prior
and is integrated over instead of being fixed at a point estimate:

    alpha_i  = sigma * z_i,        z_i  ~ Normal(0, 1)      (non-centred)
    beta_j   = tau * (w_j - mean(w)),  w_j ~ Normal(0, 1)   (sum to zero)
    sigma    ~ HalfNormal(2),      tau  ~ HalfNormal(2)
    cut_1    ~ Normal(0, 3),       cut_k = cut_1 + sum_{l<k} exp(d_l),
    each cutpoint ~ Normal(0, 3)   (prior placed on the cutpoints themselves)

The context effects are a second random effect (crossed effects, as in the
spec), so a context rated only a few times is pulled towards the average
context. Passing `tau_fixed` instead fixes tau, which turns the context
effects into near-fixed effects with a Normal(0, tau_fixed) prior; with a
large value this mimics the empirical-Bayes estimator's treatment of
contexts and isolates the effect of integrating over global parameters.

The non-centred form (sampling z and scaling by sigma) avoids the "funnel"
that makes hierarchical models hard to sample when sigma is small. Centring
the context effects (they sum to zero, as in `pooling.py`) removes a
direction in which their mean and the cutpoints can trade off, which the
likelihood cannot tell apart and which otherwise mixes slowly. The implied
prior is beta ~ Normal(0, tau^2 (I - 11'/J)) for J contexts.

Unconstrained parameter vector, in order:
    z (n_resp), w (n_ctx), log sigma, log tau, cut_1, d_1..d_3
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.special import expit

import hmc
from pooling import K, category_probs

PRIOR_SD_SCALE = 2.0   # half-normal scale for sigma and tau
PRIOR_SD_CUT = 3.0


def _ordinal_parts(eta, y, cut):
    """Per-observation log-likelihood and its derivatives with respect to the
    upper (a) and lower (b) thresholds. See ordinal_loglik_grad."""
    C = eta.shape[0]
    big = 1e6
    cut_pad = np.concatenate([np.full((C, 1), -big), cut, np.full((C, 1), big)], axis=1)
    a = cut_pad[:, y + 1] - eta
    b = cut_pad[:, y] - eta
    fa, fb = expit(a), expit(b)
    ga, gb = expit(-a), expit(-b)
    p = np.where(a + b > 0, gb - ga, fa - fb)
    p = np.maximum(p, 1e-300)
    return np.log(p), fa * ga / p, -fb * gb / p


def ordinal_loglik_grad(eta, y, cut, onehots=None):
    """Log-likelihood of ordered-logit observations and its gradients.

    eta: (C, N); y: (N,) categories 0..K-1; cut: (C, K-1) increasing.
    Returns (loglik (C, N), d/d eta (C, N), d/d cut (C, K-1)).

    With a = cut_y - eta and b = cut_{y-1} - eta (padded with +/- infinity
    for the end categories), p = F(a) - F(b), computed as
    (1 - F(b)) - (1 - F(a)) when a + b > 0 to avoid cancellation near 1.
    d log p / d a = f(a) / p and d log p / d b = -f(b) / p, f = F (1 - F)."""
    ll, da, db = _ordinal_parts(eta, y, cut)
    d_eta = -(da + db)
    if onehots is None:
        onehots = _onehots(y)
    upper, lower = onehots
    # cut_k is the upper threshold when y == k and the lower one when y == k + 1.
    d_cut = da @ upper + db @ lower
    return ll, d_eta, d_cut


def _onehots(y):
    k = np.arange(K - 1)
    return ((y[:, None] == k).astype(float), (y[:, None] == k + 1).astype(float))


@dataclass
class Model:
    resp: np.ndarray
    ctx: np.ndarray
    y: np.ndarray
    n_resp: int
    n_ctx: int
    tau_fixed: float | None = None

    def __post_init__(self):
        n = len(self.y)
        self.R = sparse.csr_matrix((np.ones(n), (np.arange(n), self.resp)),
                                   shape=(n, self.n_resp))
        self.Cm = sparse.csr_matrix((np.ones(n), (np.arange(n), self.ctx)),
                                    shape=(n, self.n_ctx))
        self.dim = self.n_resp + self.n_ctx + 2 + K - 1
        self.onehots = _onehots(self.y)

    # ---- parameter transforms
    def unpack(self, x):
        nr, nc = self.n_resp, self.n_ctx
        z = x[:, :nr]
        w = x[:, nr:nr + nc]
        log_sigma = x[:, nr + nc]
        log_tau = x[:, nr + nc + 1]
        c1 = x[:, nr + nc + 2]
        d = x[:, nr + nc + 3:]
        sigma = np.exp(log_sigma)
        tau = np.full_like(sigma, self.tau_fixed) if self.tau_fixed else np.exp(log_tau)
        cut = c1[:, None] + np.concatenate([np.zeros((len(c1), 1)),
                                            np.cumsum(np.exp(d), axis=1)], axis=1)
        return z, w, sigma, tau, cut, d, log_tau

    def constrained(self, x):
        """Natural-scale parameters for draws x (..., dim)."""
        shape = x.shape[:-1]
        x2 = x.reshape(-1, self.dim)
        z, w, sigma, tau, cut, _, _ = self.unpack(x2)
        out = {"alpha": sigma[:, None] * z,
               "beta": tau[:, None] * (w - w.mean(axis=1, keepdims=True)),
               "sigma": sigma, "tau": tau, "cut": cut}
        return {k: v.reshape(shape + v.shape[1:]) for k, v in out.items()}

    # ---- log posterior and gradient
    def logp_grad(self, x):
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            return self._logp_grad(x)

    def _logp_grad(self, x):
        nr, nc = self.n_resp, self.n_ctx
        z, w, sigma, tau, cut, d, log_tau = self.unpack(x)
        wc = w - w.mean(axis=1, keepdims=True)
        eta = sigma[:, None] * (self.R @ z.T).T + tau[:, None] * (self.Cm @ wc.T).T
        ll, d_eta, d_cut = ordinal_loglik_grad(eta, self.y, cut, self.onehots)
        lp = ll.sum(axis=1)
        g = np.zeros_like(x)
        g_z_lik = (self.R.T @ d_eta.T).T            # sum of d_eta per respondent
        g_w_lik = (self.Cm.T @ d_eta.T).T
        # z, w: likelihood + standard normal prior.
        g[:, :nr] = sigma[:, None] * g_z_lik - z
        g[:, nr:nr + nc] = tau[:, None] * (g_w_lik - g_w_lik.mean(axis=1, keepdims=True)) - w
        lp += -0.5 * (z ** 2).sum(axis=1) - 0.5 * (w ** 2).sum(axis=1)
        # log sigma: d eta / d log sigma = alpha; half-normal prior + Jacobian.
        s2 = PRIOR_SD_SCALE ** 2
        g[:, nr + nc] = (z * g_z_lik).sum(axis=1) * sigma - sigma ** 2 / s2 + 1.0
        lp += -0.5 * sigma ** 2 / s2 + np.log(sigma)
        if self.tau_fixed:
            g[:, nr + nc + 1] = -log_tau      # inert coordinate, standard normal
            lp += -0.5 * log_tau ** 2
        else:
            g[:, nr + nc + 1] = (wc * g_w_lik).sum(axis=1) * tau - tau ** 2 / s2 + 1.0
            lp += -0.5 * tau ** 2 / s2 + np.log(tau)
        # Cutpoints: Normal(0, 3) prior on each cut_k, plus Jacobian of exp(d).
        g_cut = d_cut - cut / PRIOR_SD_CUT ** 2
        lp += -0.5 * (cut ** 2).sum(axis=1) / PRIOR_SD_CUT ** 2 + d.sum(axis=1)
        # cut_k = c1 + sum_{l<k} exp(d_l): d cut_k / d c1 = 1, d cut_k / d d_l = exp(d_l) for l < k.
        g[:, nr + nc + 2] = g_cut.sum(axis=1)
        tail = np.cumsum(g_cut[:, ::-1], axis=1)[:, ::-1]      # sum_{k >= l} g_cut_k
        g[:, nr + nc + 3:] = tail[:, 1:] * np.exp(d) + 1.0
        lp = np.where(np.isfinite(lp), lp, -np.inf)
        return lp, g


@dataclass
class Posterior:
    model: Model
    samples: hmc.Samples
    params: dict          # natural-scale draws, each (chains * draws, ...)
    diagnostics: dict

    def predict(self, resp, ctx, max_draws=1000):
        """Posterior predictive category probabilities (n, K), averaged over draws."""
        a, b, c = self.params["alpha"], self.params["beta"], self.params["cut"]
        s = len(a)
        idx = np.linspace(0, s - 1, min(s, max_draws)).astype(int)
        out = np.zeros((len(resp), K))
        for i in idx:
            out += category_probs(a[i, resp] + b[i, ctx], c[i])
        return out / len(idx)

    def alpha_interval(self, level):
        lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
        return np.quantile(self.params["alpha"], [lo, hi], axis=0)


def fit(resp, ctx, y, n_resp, n_ctx, chains=4, warmup=500, draws=1000, seed=0,
        tau_fixed=None, diagnose=True):
    """Sample the posterior; returns a Posterior with diagnostics over the
    global parameters and every respondent and context effect."""
    model = Model(np.asarray(resp), np.asarray(ctx), np.asarray(y), n_resp, n_ctx, tau_fixed)
    rng = np.random.default_rng(seed + 1000)
    x0 = rng.uniform(-1, 1, (chains, model.dim)) * 0.5
    x0[:, n_resp + n_ctx + 2] += -1.5                 # first cutpoint start
    samples = hmc.sample(model.logp_grad, x0, n_warmup=warmup, n_draws=draws, seed=seed)
    params = model.constrained(samples.draws.reshape(-1, model.dim))
    diag = {}
    if diagnose:
        nat = model.constrained(samples.draws)        # (chains, draws, ...)
        cols = [nat["alpha"], nat["beta"], nat["sigma"][..., None], nat["cut"]]
        if tau_fixed is None:
            cols.append(nat["tau"][..., None])
        s = hmc.summary(np.concatenate(cols, axis=2))
        diag = {"rhat_max": s["rhat_max"], "ess_bulk_min": s["ess_bulk_min"],
                "ess_tail_min": s["ess_tail_min"],
                "divergent": int(samples.divergent.sum()),
                "accept_mean": float(samples.accept.mean()),
                "leapfrog_per_chain": int(samples.n_leapfrog)}
    return Posterior(model, samples, params, diag)


def grid_quantiles(post, qs, grid=None):
    """Quantiles of grid posteriors post (n, G) by linear interpolation of the CDF."""
    from pooling import GRID
    grid = GRID if grid is None else grid
    cdf = np.cumsum(post, axis=1)
    out = np.empty((len(qs), post.shape[0]))
    for i, q in enumerate(qs):
        for r in range(post.shape[0]):
            out[i, r] = np.interp(q, cdf[r], grid)
    return out


def rao_blackwell_alpha(posterior, n_draws=200):
    """Each respondent's marginal posterior for alpha on the pooling.GRID,
    computed independently of the alpha draws: for a subset of draws of the
    global parameters (cutpoints, context effects, sigma), compute the exact
    conditional grid posterior p(alpha_i | y_i, globals) as pooling.py does,
    then average. Agreement with the sampled alpha draws checks the sampler."""
    from pooling import GRID, _grid_loglik
    m, prm = posterior.model, posterior.params
    s = len(prm["sigma"])
    idx = np.linspace(0, s - 1, n_draws).astype(int)
    acc = np.zeros((m.n_resp, len(GRID)))
    for i in idx:
        ll = _grid_loglik(m.resp, m.ctx, m.y, prm["cut"][i], prm["beta"][i], m.n_resp)
        lp = ll - 0.5 * (GRID / prm["sigma"][i]) ** 2
        lp -= lp.max(axis=1, keepdims=True)
        w = np.exp(lp)
        acc += w / w.sum(axis=1, keepdims=True)
    return acc / len(idx)


def fit_partial_analytic(resp, ctx, y, n_resp, n_ctx):
    """The empirical-Bayes estimator of pooling.fit_partial (same model, same
    grid, same parameterisation), but optimised with an analytic gradient of
    the marginal likelihood instead of finite differences. pooling.fit_partial
    needs one likelihood evaluation per parameter per gradient, which becomes
    slow with many contexts; this version gives the same optimum (checked in
    validate_mcmc.py) and is used for the 40-context panels.

    Gradient: with W_ig the grid posterior of respondent i, the derivative of
    sum_i log sum_g exp(L_ig + log prior_g) is sum_n sum_g W_(i(n), g) times
    the derivative of rating n's log-likelihood at grid point g, plus the
    prior term sum_i sum_g W_ig d log prior_g."""
    from scipy.optimize import minimize
    from scipy.special import logsumexp
    from pooling import GRID, Fit, _grid_loglik, _theta0, _unpack
    resp, ctx, y = map(np.asarray, (resp, ctx, y))
    upper, lower = _onehots(y)
    G = len(GRID)

    def nll_grad(theta):
        cut, beta, rest = _unpack(theta, n_ctx)
        sigma = np.exp(rest[0])
        eta = GRID[:, None] + beta[ctx][None, :]                     # (G, N)
        ll, da, db = _ordinal_parts(eta, y, np.broadcast_to(cut, (G, K - 1)))
        L = np.zeros((G, n_resp))
        np.add.at(L.T, resp, ll.T)
        lw = -0.5 * (GRID / sigma) ** 2
        lprior = lw - logsumexp(lw)
        tot = L.T + lprior[None, :]                                  # (n_resp, G)
        norm = logsumexp(tot, axis=1, keepdims=True)
        W = np.exp(tot - norm)
        value = -norm.sum()
        Wn = W[resp].T                                               # (G, N)
        g_eta = (Wn * -(da + db)).sum(axis=0)                        # (N,)
        g_beta = np.bincount(ctx, weights=g_eta, minlength=n_ctx)
        g_cut = ((Wn * da).sum(axis=0) @ upper) + ((Wn * db).sum(axis=0) @ lower)
        prior_w = np.exp(lprior)
        z2 = (GRID / sigma) ** 2
        g_logsig = (W.sum(axis=0) * (z2 - prior_w @ z2)).sum()
        g = np.zeros_like(theta)
        g[0] = g_cut.sum()
        tail = np.cumsum(g_cut[::-1])[::-1]
        g[1:K - 1] = tail[1:] * np.exp(theta[1:K - 1])
        g[K - 1:K - 1 + n_ctx - 1] = g_beta[:-1] - g_beta[-1]
        g[-1] = g_logsig
        return value, -g

    res = minimize(nll_grad, _theta0(n_ctx, True), jac=True, method="L-BFGS-B")
    cut, beta, rest = _unpack(res.x, n_ctx)
    sigma = float(np.exp(rest[0]))
    lw = -0.5 * (GRID / sigma) ** 2
    lp = _grid_loglik(resp, ctx, y, cut, beta, n_resp) + (lw - logsumexp(lw))[None, :]
    post = np.exp(lp - logsumexp(lp, axis=1, keepdims=True))
    return Fit("partial", cut, beta, sigma=sigma, post=post)
