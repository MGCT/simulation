"""Outcome metrics shared across models (and later, the LLM runs)."""

import numpy as np


def clusters(x, gap=0.02):
    """Group opinions into clusters split at sorted gaps larger than `gap`.

    Returns (centers, sizes), both sorted by center. In converged DW/HK runs
    clusters are near-point-masses separated by >= eps, so any small gap
    threshold finds them; 0.02 also tolerates not-quite-converged runs.
    """
    xs = np.sort(np.asarray(x))
    if xs.size == 0:
        return np.array([], dtype=float), np.array([], dtype=int)
    breaks = np.flatnonzero(np.diff(xs) > gap) + 1
    groups = np.split(xs, breaks)
    centers = np.array([g.mean() for g in groups])
    sizes = np.array([len(g) for g in groups])
    return centers, sizes


def major_cluster_count(x, gap=0.02, min_frac=0.05):
    """Clusters holding at least `min_frac` of agents.

    The 1/(2*eps) rule counts major clusters only — DW also produces tiny
    extremist "wing" clusters (a few % of agents) at intermediate eps, which
    this threshold excludes.
    """
    _, sizes = clusters(x, gap=gap)
    return int(np.sum(sizes >= min_frac * len(x)))


# Std of a uniform distribution on [0, 1]. The initial condition, and so the
# "nothing happened" reference point for dispersion.
UNIFORM_STD = 1.0 / np.sqrt(12.0)  # 0.2887


def dispersion(x):
    """Standard deviation of opinions -- how spread out the society is.

    Topology-robust, unlike cluster counting. Reference points:
      ~0.289  untouched uniform initial condition (nothing happened)
      ~0.20   two camps at 0.3 / 0.7 (polarized)
      ~0.00   consensus

    Cluster counting silently fails on sparse graphs (lattices), where the
    final state is a spatial patchwork forming a near-continuum of opinion
    VALUES rather than tight point-masses. A gap-based cluster finder sees no
    gaps and reports "one cluster" -- i.e. it reads maximal fragmentation as
    perfect consensus. Dispersion has no such blind spot.
    """
    return float(np.std(x))


def is_consensus(x, tol=0.05):
    """Consensus = the society has genuinely collapsed to one view.

    Defined on dispersion rather than cluster count so the answer means the
    same thing on every topology.
    """
    return dispersion(x) < tol


def mean_pairwise_disagreement(x):
    """Mean absolute distance between all unordered pairs of agents."""
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return 0.0
    distances = np.abs(x[:, None] - x[None, :])
    return float(distances[np.triu_indices(len(x), k=1)].mean())


def largest_cluster_share(x, gap=0.02):
    """Fraction of the society belonging to the largest opinion cluster."""
    _, sizes = clusters(x, gap=gap)
    return float(sizes.max() / len(x)) if len(x) else 0.0


def bimodality_coefficient(x):
    """(skew^2 + 1) / kurtosis; > ~0.55 suggests bimodality (uniform = 0.55)."""
    x = np.asarray(x)
    n = len(x)
    if n < 4:
        return np.nan
    m = x.mean()
    s = x.std()
    if s == 0:
        return 0.0
    skew = np.mean(((x - m) / s) ** 3)
    kurt = np.mean(((x - m) / s) ** 4)
    correction = 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))
    return (skew**2 + 1) / (kurt + correction - 3)
