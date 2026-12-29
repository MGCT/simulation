"""Regenerate the full-Bayes (MCMC) comparison page numbers and charts.

Compares the empirical-Bayes partial-pooling estimator (`pooling.py`) with
full posterior sampling (`full_bayes.py`, HMC from `hmc.py`) in three
simulated settings:

A. the five 500-respondent panels used on RESULTS.md (same seeds, same split);
B. small panels (20, 40 and 80 respondents, 10 seeds each), where the
   population spread sigma is poorly determined;
C. panels with 40 contexts of very unequal popularity and large context
   effects, where some contexts are rare and extreme, tested on fresh
   ratings spread evenly over contexts.

Offline and deterministic (fixed seeds). Panels are fitted in parallel worker
processes; about 40 seconds with 8 workers, two minutes with 4.

    uv run --locked --project 03-bayesian-calibration python 03-bayesian-calibration/make_mcmc_results.py
"""

from __future__ import annotations

import json
import os

# One BLAS thread per worker process: the matrices are small, and several
# multi-threaded workers on one machine slow each other down badly.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import full_bayes as FB
import pooling as P

OUT = Path(__file__).parent / "report"
LEVELS = [0.5, 0.8, 0.9]
MAIN_SEEDS = [0, 1, 2, 3, 4]
SMALL_SIZES = [20, 40, 80]
SMALL_SEEDS = list(range(10))
REPLICATION_SEEDS = list(range(100, 110))   # fresh seeds, 20-respondent panels only
RARE_SEEDS = [0, 1, 2]
FLAT_TAU = 5.0
SMALL_MCMC = {}  # same sampler settings as A (500 warm-up + 1000 draws per chain)
NAMES = {"eb": "empirical Bayes (pooling.py)", "fb": "full Bayes, crossed effects",
         "fb_flat": "full Bayes, near-fixed contexts"}

BLUE, ORANGE, AQUA, INK, MUTED, GRIDC = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e5e5e5"
COLOURS = {"eb": ORANGE, "fb": BLUE, "fb_flat": AQUA}
plt.rcParams.update({
    "svg.hashsalt": "simulation-results", "font.size": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlesize": 11,
    "axes.grid": True, "grid.color": GRIDC, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 2,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, format="svg", metadata={"Date": None})
    plt.close(fig)


def rounded(v):
    if isinstance(v, dict):
        return {k: rounded(x) for k, x in v.items()}
    if isinstance(v, list):
        return [rounded(x) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    return round(float(v), 4) if isinstance(v, (float, np.floating)) else v


def alpha_intervals(kind, fit, level):
    """Central posterior interval for every respondent effect, (2, n_resp)."""
    q = [(1 - level) / 2, 1 - (1 - level) / 2]
    if kind == "eb":
        return FB.grid_quantiles(fit.post, q)
    return np.quantile(fit.params["alpha"], q, axis=0)


def predictive_scores(probs, y):
    out = {"rps": P.rps(probs, y), "log_score": P.log_score(probs, y), "coverage": {},
           "set_size_0.9": P.expected_coverage(probs, y, 0.9)[1]}
    for lv in LEVELS:
        out["coverage"][str(lv)] = P.expected_coverage(probs, y, lv)[0]
    return out


def fit_all(r, c, y, n_resp, n_ctx, seed, variants, analytic_eb=False, **mcmc):
    eb_fit = FB.fit_partial_analytic if analytic_eb else P.fit_partial
    fits, diags = {"eb": eb_fit(r, c, y, n_resp, n_ctx)}, {}
    if "fb" in variants:
        fits["fb"] = FB.fit(r, c, y, n_resp, n_ctx, seed=seed, **mcmc)
    if "fb_flat" in variants:
        fits["fb_flat"] = FB.fit(r, c, y, n_resp, n_ctx, seed=seed, tau_fixed=FLAT_TAU, **mcmc)
    for k, f in fits.items():
        if k != "eb":
            diags[k] = f.diagnostics
    return fits, diags


def sigma_summary(kind, fit):
    if kind == "eb":
        return {"point": fit.sigma}
    lo, med, hi = np.quantile(fit.params["sigma"], [0.05, 0.5, 0.95])
    return {"point": med, "lo90": lo, "hi90": hi}


# ------------------------------------------------------------------- tasks
# Each task fits one panel and returns plain arrays, so tasks can run in
# parallel processes; every task is seeded, so the result does not depend on
# the number of workers.

def task_main(seed):
    panel = P.simulate_panel(seed=seed)
    train, calib, ev = P.split(panel, seed=seed)
    r, c, y = panel.resp[train], panel.ctx[train], panel.y[train]
    fits, diags = fit_all(r, c, y, panel.n_resp, panel.n_ctx, seed, ("fb",))
    rated = np.bincount(r, minlength=panel.n_resp) > 0
    extreme = np.abs(panel.alpha) > 2.4
    out = {"seed": seed, "diagnostics": diags["fb"], "models": {}, "hits": {}, "extreme": {}}
    for k, f in fits.items():
        pr = f.predict(panel.resp[ev], panel.ctx[ev])
        m = predictive_scores(pr, panel.y[ev])
        m["sigma"] = sigma_summary(k, f)
        b_hat = f.beta if k == "eb" else f.params["beta"].mean(0)
        m["beta_rmse"] = float(np.sqrt(np.mean((b_hat - panel.beta) ** 2)))
        out["models"][k] = m
        out["hits"][k] = {}
        for lv in LEVELS:
            lo, hi = alpha_intervals(k, f, lv)
            hit = (lo <= panel.alpha) & (panel.alpha <= hi)
            out["hits"][k][str(lv)] = hit[rated]
            if lv == 0.8:
                out["extreme"][k] = hit[rated & extreme]
    rb = FB.rao_blackwell_alpha(fits["fb"])
    out["hits"]["fb_rao_blackwell"] = {}
    for lv in LEVELS:
        lo, hi = FB.grid_quantiles(rb, [(1 - lv) / 2, 1 - (1 - lv) / 2])
        out["hits"]["fb_rao_blackwell"][str(lv)] = ((lo <= panel.alpha) & (panel.alpha <= hi))[rated]
    s = out["models"]["fb"]["sigma"]
    out["sigma_true_in_fb_90"] = bool(s["lo90"] < panel.sigma < s["hi90"])
    return out


def task_small(n, seed):
    panel = P.simulate_panel(n_resp=n, seed=seed)
    train, calib, ev = P.split(panel, n_cold=max(2, n // 6), seed=seed)
    held = calib | ev
    r, c, y = panel.resp[train], panel.ctx[train], panel.y[train]
    fits, diags = fit_all(r, c, y, panel.n_resp, panel.n_ctx, seed, ("fb", "fb_flat"),
                          **SMALL_MCMC)
    rated = np.bincount(r, minlength=panel.n_resp) > 0
    out = {"diagnostics": list(diags.values()), "models": {}}
    for k, f in fits.items():
        m = {"probs": f.predict(panel.resp[held], panel.ctx[held]), "y": panel.y[held],
             "hits": {}, "sigma": sigma_summary(k, f)}
        for lv in LEVELS:
            lo, hi = alpha_intervals(k, f, lv)
            m["hits"][str(lv)] = ((lo <= panel.alpha) & (panel.alpha <= hi))[rated]
        if k != "eb":
            m["sigma_covered"] = bool(m["sigma"]["lo90"] < panel.sigma < m["sigma"]["hi90"])
        out["models"][k] = m
    return out


def simulate_rare(n_resp=300, n_ctx=40, sigma=1.2, beta_sd=1.5, mean_obs=5.0, seed=0):
    """Like pooling.simulate_panel, but context popularity falls off as
    1 / rank, so a few contexts get most ratings and many get very few."""
    rng = np.random.default_rng(seed + 500)
    alpha = rng.normal(0, sigma, n_resp)
    beta = rng.normal(0, beta_sd, n_ctx)
    beta -= beta.mean()
    cut = np.array([-2.2, -0.8, 0.6, 2.0])
    weight = 1.0 / np.arange(1, n_ctx + 1)
    weight = weight[rng.permutation(n_ctx)]
    weight /= weight.sum()
    resp, ctx = [], []
    for i in range(n_resp):
        n = min(rng.geometric(1.0 / mean_obs), 30)
        resp.extend([i] * n)
        ctx.extend(rng.choice(n_ctx, size=n, replace=True, p=weight))
    resp, ctx = np.array(resp), np.array(ctx)
    probs = P.category_probs(alpha[resp] + beta[ctx], cut)
    y = (rng.random(len(resp))[:, None] > np.cumsum(probs, axis=1)[:, :-1]).sum(axis=1)
    return P.Panel(resp, ctx, y, alpha, beta, cut, sigma, n_resp, n_ctx)


RARE_BUCKETS = [(0, 10, "0-10"), (11, 30, "11-30"), (31, 10**6, "31+")]
RARE_TEST_PER_CONTEXT = 50


def task_rare(seed):
    """Fit on all observed ratings; test on fresh ratings simulated from the
    true parameters, the same number for every context, so rare contexts get
    as many test ratings as common ones."""
    panel = simulate_rare(seed=seed)
    r, c, y = panel.resp, panel.ctx, panel.y
    fits, diags = fit_all(r, c, y, panel.n_resp, panel.n_ctx, seed, ("fb", "fb_flat"),
                          analytic_eb=True, **SMALL_MCMC)
    rng = np.random.default_rng(seed + 900)
    t_ctx = np.repeat(np.arange(panel.n_ctx), RARE_TEST_PER_CONTEXT)
    t_resp = rng.integers(0, panel.n_resp, len(t_ctx))
    pt = P.category_probs(panel.alpha[t_resp] + panel.beta[t_ctx], panel.cut)
    t_y = (rng.random(len(t_ctx))[:, None] > np.cumsum(pt, axis=1)[:, :-1]).sum(axis=1)
    ctx_n = np.bincount(c, minlength=panel.n_ctx)
    worst = int(np.argmax(np.abs(fits["eb"].beta - panel.beta)))
    out_worst = {"seed": seed, "context": worst, "eb_estimate": fits["eb"].beta[worst],
                 "fb_posterior_mean": fits["fb"].params["beta"][:, worst].mean(),
                 "truth": panel.beta[worst], "training_ratings": int(ctx_n[worst]),
                 "rating_counts_1_to_5": np.bincount(y[c == worst], minlength=5).tolist()}
    out = {"diagnostics": list(diags.values()), "ctx_n": ctx_n, "t_ctx": t_ctx, "y": t_y,
           "worst": out_worst,
           "beta_true": panel.beta, "models": {},
           "oracle_probs": pt}
    for k, f in fits.items():
        m = {"probs": f.predict(t_resp, t_ctx),
             "beta_hat": f.beta if k == "eb" else f.params["beta"].mean(0)}
        if k != "eb":
            lo, hi = np.quantile(f.params["beta"], [0.1, 0.9], axis=0)
            m["beta_hit"] = (lo <= panel.beta) & (panel.beta <= hi)
        out["models"][k] = m
    return out


def _run(job):
    kind, args = job
    return {"main": task_main, "small": task_small, "replication": task_small,
            "rare": task_rare}[kind](*args)


# --------------------------------------------------------------- aggregation

def aggregate_main(rows):
    agg = {"models": {}}
    for k in ("eb", "fb"):
        ms = [r["models"][k] for r in rows]
        agg["models"][k] = {
            "rps": np.mean([m["rps"] for m in ms]),
            "log_score": np.mean([m["log_score"] for m in ms]),
            "coverage": {lv: np.mean([m["coverage"][lv] for m in ms]) for lv in map(str, LEVELS)},
            "set_size_0.9": np.mean([m["set_size_0.9"] for m in ms]),
            "beta_rmse": np.mean([m["beta_rmse"] for m in ms]),
        }
    agg["alpha_interval_coverage"] = {
        k: {str(lv): np.mean(np.concatenate([r["hits"][k][str(lv)] for r in rows]))
            for lv in LEVELS} for k in ("eb", "fb", "fb_rao_blackwell")}
    agg["alpha_80_coverage_extreme"] = {
        k: np.mean(np.concatenate([r["extreme"][k] for r in rows])) for k in ("eb", "fb")}
    agg["n_extreme_respondents"] = int(sum(len(r["extreme"]["fb"]) for r in rows))
    agg["n_rated_respondents"] = int(sum(len(r["hits"]["fb"]["0.8"]) for r in rows))
    agg["max_abs_rps_gap"] = max(abs(r["models"]["eb"]["rps"] - r["models"]["fb"]["rps"])
                                 for r in rows)
    agg["sigma_true_in_fb_90_count"] = int(sum(r["sigma_true_in_fb_90"] for r in rows))
    agg["rhat_max"] = max(r["diagnostics"]["rhat_max"] for r in rows)
    agg["ess_bulk_min"] = min(r["diagnostics"]["ess_bulk_min"] for r in rows)
    agg["ess_tail_min"] = min(r["diagnostics"]["ess_tail_min"] for r in rows)
    agg["divergent_total"] = int(sum(r["diagnostics"]["divergent"] for r in rows))
    per_seed = [{k: r[k] for k in ("seed", "diagnostics", "models", "sigma_true_in_fb_90")}
                for r in rows]
    return {"per_seed": per_seed, "aggregate": agg}


def aggregate_small(by_size):
    out = {}
    for n, tasks in by_size.items():
        diag = [d for t in tasks for d in t["diagnostics"]]
        res = {"ratings_held_out": int(sum(len(t["models"]["eb"]["y"]) for t in tasks)),
               "rated_respondents": int(sum(len(t["models"]["eb"]["hits"]["0.8"]) for t in tasks)),
               "models": {}}
        for k in NAMES:
            ms = [t["models"][k] for t in tasks]
            m = predictive_scores(np.concatenate([x["probs"] for x in ms]),
                                  np.concatenate([x["y"] for x in ms]))
            m["alpha_interval_coverage"] = {
                str(lv): np.mean(np.concatenate([x["hits"][str(lv)] for x in ms])) for lv in LEVELS}
            m["sigma_points"] = [x["sigma"]["point"] for x in ms]
            if k != "eb":
                m["sigma_true_in_90_count"] = int(sum(x["sigma_covered"] for x in ms))
            res["models"][k] = m
        res["eb_sigma_below_half_truth"] = int(sum(
            t["models"]["eb"]["sigma"]["point"] < 0.6 for t in tasks))
        res["rhat_max"] = max(d["rhat_max"] for d in diag)
        res["fits"] = len(diag)
        res["fits_rhat_above_1.01"] = int(sum(d["rhat_max"] > 1.01 for d in diag))
        res["ess_bulk_min"] = min(d["ess_bulk_min"] for d in diag)
        res["divergent_total"] = int(sum(d["divergent"] for d in diag))
        out[str(n)] = res
    return out


def aggregate_rare(tasks):
    res = {"models": {}, "buckets": [b[2] for b in RARE_BUCKETS], "contexts_per_bucket": {}}
    for lo_n, hi_n, label in RARE_BUCKETS:
        res["contexts_per_bucket"][label] = int(sum(
            ((t["ctx_n"] >= lo_n) & (t["ctx_n"] <= hi_n)).sum() for t in tasks))
    for k in list(NAMES) + ["oracle"]:
        m = {}
        for lo_n, hi_n, label in RARE_BUCKETS:
            probs, ys, errs = [], [], []
            for t in tasks:
                n_of = t["ctx_n"][t["t_ctx"]]
                sel = (n_of >= lo_n) & (n_of <= hi_n)
                probs.append(t["oracle_probs"][sel] if k == "oracle" else t["models"][k]["probs"][sel])
                ys.append(t["y"][sel])
                if k != "oracle":
                    csel = (t["ctx_n"] >= lo_n) & (t["ctx_n"] <= hi_n)
                    errs.append(t["models"][k]["beta_hat"][csel] - t["beta_true"][csel])
            s = predictive_scores(np.concatenate(probs), np.concatenate(ys))
            s["n_ratings"] = int(sum(len(v) for v in ys))
            if k != "oracle":
                e = np.concatenate(errs)
                s["beta_rmse"] = float(np.sqrt(np.mean(e ** 2)))
                s["beta_max_abs_error"] = float(np.abs(e).max())
            m[label] = s
        if k in ("fb", "fb_flat"):
            m["beta_80_interval_coverage"] = float(np.mean(np.concatenate(
                [t["models"][k]["beta_hit"] for t in tasks])))
        res["models"][k] = m
    res["eb_worst_context"] = max((t["worst"] for t in tasks),
                                  key=lambda w: abs(w["eb_estimate"] - w["truth"]))
    diag = [d for t in tasks for d in t["diagnostics"]]
    res["rhat_max"] = max(d["rhat_max"] for d in diag)
    res["fits"] = len(diag)
    res["fits_rhat_above_1.01"] = int(sum(d["rhat_max"] > 1.01 for d in diag))
    res["ess_bulk_min"] = min(d["ess_bulk_min"] for d in diag)
    res["divergent_total"] = int(sum(d["divergent"] for d in diag))
    return res


# ------------------------------------------------------------------- charts

def charts(main, small, rare):
    # Chart 1: interval coverage for respondent effects by panel size.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    sizes = SMALL_SIZES + [500]
    x = np.arange(len(sizes))
    for k in ("eb", "fb"):
        a = [small[str(n)]["models"][k]["alpha_interval_coverage"]["0.8"] for n in SMALL_SIZES]
        a.append(main["aggregate"]["alpha_interval_coverage"][k]["0.8"])
        axes[0].plot(x, a, "o-", ms=6, color=COLOURS[k], label=NAMES[k])
        p = [small[str(n)]["models"][k]["coverage"]["0.8"] for n in SMALL_SIZES]
        p.append(main["aggregate"]["models"][k]["coverage"]["0.8"])
        axes[1].plot(x, p, "o-", ms=6, color=COLOURS[k], label=NAMES[k])
    for ax, title in zip(axes, ("80% intervals for each person's effect",
                                "80% prediction sets for held-out ratings")):
        ax.axhline(0.8, color=MUTED, lw=1, ls=":")
        ax.set_xticks(x, [str(n) for n in sizes])
        ax.set(xlabel="respondents in the panel", ylabel="achieved coverage", title=title,
               ylim=(0.5, 0.95))
    axes[0].legend(loc="lower right")
    fig.suptitle("Small panels: plugging in point estimates makes intervals too narrow",
                 fontsize=11)
    save(fig, "mcmc_small_panels.svg")

    # Chart 2: rare contexts.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    labels = rare["buckets"]
    x = np.arange(len(labels))
    for k in NAMES:
        m = rare["models"][k]
        axes[0].plot(x, [m[b]["coverage"]["0.8"] for b in labels], "o-", ms=6,
                     color=COLOURS[k], label=NAMES[k])
        axes[1].plot(x, [m[b]["beta_rmse"] for b in labels], "o-", ms=6, color=COLOURS[k],
                     label=NAMES[k])
    axes[0].axhline(0.8, color=MUTED, lw=1, ls=":")
    axes[0].set(ylabel="achieved coverage of 80% prediction sets", ylim=(0.5, 0.95),
                title="Fresh test ratings, by how often the context was rated")
    axes[1].set(ylabel="error in context effect (RMSE)",
                title="Context effects, by how often the context was rated")
    for ax in axes:
        ax.set_xticks(x, labels)
        ax.set_xlabel("training ratings of the context")
    axes[0].legend(loc="lower right", fontsize=9)
    save(fig, "mcmc_rare_contexts.svg")


def main():
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    jobs = ([("rare", (seed,)) for seed in RARE_SEEDS]
            + [("main", (seed,)) for seed in MAIN_SEEDS]
            + [("small", (n, seed)) for n in SMALL_SIZES for seed in SMALL_SEEDS]
            + [("replication", (20, seed)) for seed in REPLICATION_SEEDS])
    workers = min(8, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        done = list(pool.map(_run, jobs))
    by_kind = {"main": [], "small": {str(n): [] for n in SMALL_SIZES}, "rare": [],
               "replication": {"20": []}}
    for (kind, args), res in zip(jobs, done):
        if kind in ("small", "replication"):
            by_kind[kind][str(args[0])].append(res)
        else:
            by_kind[kind].append(res)
    results = rounded({
        "provenance": "Simulated panels with known parameters; no real respondents.",
        "settings": {
            "sampler": "HMC (hmc.py), 4 chains, 500 warm-up + 1000 draws each",
            "priors": "sigma, tau ~ HalfNormal(2); cutpoints ~ Normal(0, 3)",
            "flat_tau": FLAT_TAU, "levels": LEVELS,
            "A": {"seeds": MAIN_SEEDS, "respondents": 500, "contexts": 15},
            "B": {"sizes": SMALL_SIZES, "seeds": SMALL_SEEDS, "contexts": 15,
                  "held_out": "calibration and evaluation halves pooled",
                  "replication_seeds": REPLICATION_SEEDS},
            "C": {"seeds": RARE_SEEDS, "respondents": 300, "contexts": 40,
                  "context_sd": 1.5, "popularity": "proportional to 1 / rank",
                  "test": f"{RARE_TEST_PER_CONTEXT} fresh simulated ratings per context"},
            "extreme_respondent": "|true alpha| > 2.4 (2 sd)",
        },
        "A_main_panels": aggregate_main(by_kind["main"]),
        "B_small_panels": aggregate_small(by_kind["small"]),
        "C_rare_contexts": aggregate_rare(by_kind["rare"]),
        "B_replication_fresh_seeds": aggregate_small(by_kind["replication"]),
    })
    (OUT / "mcmc_results.json").write_text(json.dumps(results, indent=2) + "\n")
    charts(results["A_main_panels"], results["B_small_panels"], results["C_rare_contexts"])
    print(json.dumps(results["A_main_panels"]["aggregate"]))
    print(f"Wrote {OUT} in {time.time() - t0:.0f} s with {workers} worker processes")


if __name__ == "__main__":
    main()
