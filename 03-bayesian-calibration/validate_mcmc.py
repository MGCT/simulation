"""Known-answer checks for the full-Bayes phase: diagnostics, sampler, model.

Every check compares against an answer known in advance: a closed form, an
independent implementation, or a target whose moments are known. Fixed
seeds; runs in a few seconds.

    uv run --locked --project 03-bayesian-calibration python 03-bayesian-calibration/validate_mcmc.py
"""

from __future__ import annotations

import time

import numpy as np

import full_bayes as FB
import hmc
import pooling as P

checks = []
t_start = time.time()


def check(name, ok, detail):
    checks.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")


rng = np.random.default_rng(0)

print("Convergence diagnostics")
iid = rng.standard_normal((4, 1000))
check("independent draws: R-hat below 1.01", hmc.rhat(iid) < 1.01, f"{hmc.rhat(iid):.4f}")
e = hmc.ess_bulk(iid)
check("independent draws: bulk ESS near the number of draws", 3400 < e < 4600,
      f"{e:.0f} of 4000")
# AR(1) with coefficient rho has ESS = N (1 - rho) / (1 + rho) exactly in the limit.
rho, n = 0.8, 10000
ar = np.zeros((4, n))
ar[:, 0] = rng.standard_normal(4) / np.sqrt(1 - rho ** 2)
noise = rng.standard_normal((4, n))
for t in range(1, n):
    ar[:, t] = rho * ar[:, t - 1] + noise[:, t]
expect = 4 * n * (1 - rho) / (1 + rho)
got = hmc.ess(ar)
check("AR(1) chain: ESS matches N(1 - rho)/(1 + rho)", abs(got / expect - 1) < 0.15,
      f"{got:.0f} vs closed form {expect:.0f}")
shifted = rng.standard_normal((4, 1000)) + np.array([[0.0], [0.0], [0.0], [1.0]])
check("one chain shifted by 1 sd: R-hat flags it", hmc.rhat(shifted) > 1.05,
      f"{hmc.rhat(shifted):.3f}")
scaled = rng.standard_normal((4, 1000)) * np.array([[1.0], [1.0], [1.0], [3.0]])
check("one chain three times wider: folded R-hat flags it", hmc.rhat(scaled) > 1.05,
      f"{hmc.rhat(scaled):.3f} (bulk alone "
      f"{hmc._rhat_basic(hmc._rank_normal(hmc._split(scaled))):.3f})")

print("\nHamiltonian Monte Carlo on targets with known answers")
scales = np.geomspace(0.01, 10.0, 50)


def gauss(x):
    return -0.5 * np.sum((x / scales) ** 2, axis=1), -x / scales ** 2


x0 = rng.standard_normal((2, 50)) * scales
p0 = rng.standard_normal((2, 50))
errs = []
for eps in (0.004, 0.002):
    _, p1, lp1, _ = hmc.leapfrog(gauss, x0, p0, gauss(x0)[1], np.full(2, eps),
                                 np.ones((2, 50)), int(round(0.04 / eps)))
    h0 = -gauss(x0)[0] + 0.5 * (p0 ** 2).sum(1)
    errs.append(np.abs(-lp1 + 0.5 * (p1 ** 2).sum(1) - h0).mean())
check("leapfrog energy error shrinks as step size squared", 3.0 < errs[0] / errs[1] < 5.0,
      f"halving the step divides the error by {errs[0] / errs[1]:.2f} (theory 4)")
s = hmc.sample(gauss, rng.standard_normal((4, 50)), n_warmup=500, n_draws=500, seed=1)
d = s.draws.reshape(-1, 50)
z_mean = d.mean(0) / (scales / np.sqrt([hmc.ess_bulk(s.draws[:, :, j]) for j in range(50)]))
check("50-d Gaussian, scales 0.01 to 10: means within 4 Monte Carlo SE",
      np.abs(z_mean).max() < 4, f"max |z| = {np.abs(z_mean).max():.2f}")
ratio = d.std(0) / scales
check("50-d Gaussian: standard deviations within 10%", np.abs(ratio - 1).max() < 0.10,
      f"sd / truth from {ratio.min():.3f} to {ratio.max():.3f}")
m_ratio = np.sqrt(s.inv_metric.mean(0)) / scales
check("adapted metric matches the target scales within 30%",
      np.abs(m_ratio - 1).max() < 0.3, f"{m_ratio.min():.2f} to {m_ratio.max():.2f}")
cov = np.array([[1.0, 0.9], [0.9, 1.0]])
prec = np.linalg.inv(cov)


def corr2(x):
    return -0.5 * np.einsum("ci,ij,cj->c", x, prec, x), -x @ prec


s2 = hmc.sample(corr2, rng.standard_normal((4, 2)), n_warmup=500, n_draws=1000, seed=2)
r = np.corrcoef(s2.draws.reshape(-1, 2).T)[0, 1]
check("correlated 2-d Gaussian: correlation 0.9 recovered", abs(r - 0.9) < 0.03, f"{r:.3f}")

print("\nHierarchical ordinal model")
panel = P.simulate_panel(n_resp=60, n_ctx=8, seed=3)
worst = 0.0
for tau_fixed in (None, 5.0):
    m = FB.Model(panel.resp, panel.ctx, panel.y, panel.n_resp, panel.n_ctx, tau_fixed)
    x = rng.normal(0, 0.7, (2, m.dim))
    _, g = m.logp_grad(x)
    h = 1e-6
    num = np.empty_like(x)
    for j in range(m.dim):
        dx = np.zeros_like(x)
        dx[:, j] = h
        num[:, j] = (m.logp_grad(x + dx)[0] - m.logp_grad(x - dx)[0]) / (2 * h)
    worst = max(worst, np.abs(num - g).max() / np.abs(g).max())
check("analytic gradient matches finite differences", worst < 1e-6,
      f"max relative error {worst:.1e}")
eta = rng.normal(0, 2, (3, len(panel.y)))
cut = np.sort(rng.normal(0, 1.5, (3, 4)), axis=1)
ll, _, _ = FB.ordinal_loglik_grad(eta, panel.y, cut)
ref = np.stack([np.log(P.category_probs(eta[c], cut[c])[np.arange(len(panel.y)), panel.y])
                for c in range(3)])
check("log-likelihood matches pooling.category_probs", np.abs(ll - ref).max() < 1e-9,
      f"max difference {np.abs(ll - ref).max():.1e}")

# Prior only: no ratings at all. sigma must then follow HalfNormal(2), whose
# mean is 2 sqrt(2 / pi) = 1.596; this exercises the prior and Jacobian code.
empty = np.array([], dtype=int)
prior = FB.fit(empty, empty, empty, 5, 3, warmup=300, draws=1000, seed=4, diagnose=False)
sig = prior.params["sigma"]
se = sig.std() / np.sqrt(hmc.ess_bulk(prior.model.constrained(prior.samples.draws)["sigma"]))
check("prior only: sigma follows HalfNormal(2) (mean 1.596)",
      abs(sig.mean() - 2 * np.sqrt(2 / np.pi)) < 4 * se,
      f"mean {sig.mean():.3f}, Monte Carlo SE {se:.3f}")

panel = P.simulate_panel(n_resp=120, n_ctx=10, seed=5)
post = FB.fit(panel.resp, panel.ctx, panel.y, panel.n_resp, panel.n_ctx, warmup=500,
              draws=1000, seed=5)
dg = post.diagnostics
check("small panel: R-hat below 1.01 for every parameter", dg["rhat_max"] < 1.01,
      f"max {dg['rhat_max']:.4f} over {post.model.n_resp + post.model.n_ctx + 6} quantities")
check("small panel: bulk and tail ESS above 400, no divergences",
      min(dg["ess_bulk_min"], dg["ess_tail_min"]) > 400 and dg["divergent"] == 0,
      f"bulk {dg['ess_bulk_min']:.0f}, tail {dg['ess_tail_min']:.0f}, "
      f"divergent {dg['divergent']}")
lo, hi = np.quantile(post.params["sigma"], [0.05, 0.95])
check("small panel: 90% interval for sigma contains the truth", lo < panel.sigma < hi,
      f"[{lo:.2f}, {hi:.2f}] vs true {panel.sigma}")
eb = P.fit_partial(panel.resp, panel.ctx, panel.y, panel.n_resp, panel.n_ctx)
r_eb = np.corrcoef(post.params["alpha"].mean(0), eb.post @ P.GRID)[0, 1]
check("small panel: posterior means agree with empirical Bayes", r_eb > 0.98,
      f"r = {r_eb:.4f}")
eb2 = FB.fit_partial_analytic(panel.resp, panel.ctx, panel.y, panel.n_resp, panel.n_ctx)
gaps = (abs(eb2.sigma - eb.sigma), np.abs(eb2.beta - eb.beta).max(),
        np.abs(eb2.cut - eb.cut).max(), np.abs(eb2.post - eb.post).max())
check("analytic-gradient empirical Bayes reaches pooling.fit_partial's optimum",
      max(gaps) < 1e-4,
      "max differences: sigma {:.1e}, beta {:.1e}, cutpoints {:.1e}, posterior {:.1e}".format(*gaps))
rb = FB.rao_blackwell_alpha(post, n_draws=100)
rb_mean, rb_sd = rb @ P.GRID, np.sqrt(rb @ P.GRID ** 2 - (rb @ P.GRID) ** 2)
mc_mean, mc_sd = post.params["alpha"].mean(0), post.params["alpha"].std(0)
check("sampled alpha marginals match the Rao-Blackwellised grid marginals",
      np.abs(mc_mean - rb_mean).max() < 0.1 and np.abs(mc_sd / rb_sd - 1).max() < 0.1,
      f"max |mean diff| {np.abs(mc_mean - rb_mean).max():.3f}, "
      f"sd ratio {mc_sd.min() / rb_sd[np.argmin(mc_sd)]:.3f} to "
      f"{np.max(mc_sd / rb_sd):.3f}")

print(f"\n{sum(checks)}/{len(checks)} checks passed in {time.time() - t_start:.1f} s")
raise SystemExit(0 if all(checks) else 1)
