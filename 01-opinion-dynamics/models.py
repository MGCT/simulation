"""Classical opinion-dynamics models (Phase 1).

Each function simulates one model and returns the opinion trajectory as an
array of shape (n_recorded_steps, N). Conventions:

- Opinions are continuous. DeGroot/FJ work on any scale; DW/HK assume [0, 1].
- W is a row-stochastic influence matrix: W[i, j] = weight agent i puts on j.
- All randomness goes through an explicit numpy Generator for reproducibility.
"""

import numpy as np


def degroot(W, x0, n_steps=200):
    """DeGroot (1974): x(t+1) = W @ x(t).

    On a strongly connected, aperiodic influence graph this always reaches
    consensus, at the value pi @ x0 where pi is the stationary distribution
    of W (each agent's pull = its eigenvector centrality).
    """
    traj = np.empty((n_steps + 1, len(x0)))
    traj[0] = x0
    for t in range(n_steps):
        traj[t + 1] = W @ traj[t]
    return traj


def friedkin_johnsen(W, x0, lam, n_steps=200):
    """Friedkin-Johnsen (1990): x(t+1) = lam * (W @ x(t)) + (1 - lam) * x0.

    lam[i] in [0, 1] is agent i's susceptibility to social influence;
    1 - lam[i] is stubbornness (anchoring to the initial opinion x0).
    lam = 1 everywhere recovers DeGroot. With any lam[i] < 1 on a connected
    graph, the dynamics converge to a unique equilibrium with persistent
    disagreement:  x* = (I - diag(lam) W)^{-1} (I - diag(lam)) x0.
    """
    lam = np.asarray(lam)
    traj = np.empty((n_steps + 1, len(x0)))
    traj[0] = x0
    for t in range(n_steps):
        traj[t + 1] = lam * (W @ traj[t]) + (1 - lam) * x0
    return traj


def fj_equilibrium(W, x0, lam):
    """Closed-form FJ fixed point, for validating the simulation against."""
    lam = np.asarray(lam)
    N = len(x0)
    return np.linalg.solve(np.eye(N) - lam[:, None] * W, (1 - lam) * x0)


def deffuant(N, eps, mu=0.5, rng=None, max_rounds=1000, tol=1e-4, patience=20):
    """Deffuant-Weisbuch (2000): pairwise bounded confidence on [0, 1].

    Repeatedly pair up agents at random; a pair (i, j) with |x_i - x_j| < eps
    compromises by mu * (difference), otherwise nothing happens. One "round"
    here pairs everyone once (N/2 simultaneous disjoint pairs) so the update
    vectorises; the dynamics are the standard complete-graph DW model.

    Known results to replicate:
    - final major-cluster count ~ floor(1 / (2 * eps))
    - consensus for eps > 0.5 (Fortunato 2004: threshold is universal
      across network topologies)

    Stops once the largest per-round opinion change stays below `tol` for
    `patience` consecutive rounds. Returns (final_opinions, rounds_run).
    """
    rng = np.random.default_rng(rng)
    x = rng.uniform(0.0, 1.0, size=N)
    half = N // 2
    calm = 0
    for t in range(max_rounds):
        perm = rng.permutation(N)
        i, j = perm[:half], perm[half : 2 * half]
        diff = x[j] - x[i]
        close = np.abs(diff) < eps
        step = mu * diff * close
        x[i] += step
        x[j] -= step
        if np.max(np.abs(step)) < tol:
            calm += 1
            if calm >= patience:
                break
        else:
            calm = 0
    return x, t + 1


def deffuant_graph(edges, N, eps, mu=0.5, rng=None, max_rounds=400_000,
                   tol=1e-6, check_every=200):
    """Deffuant-Weisbuch restricted to a social network (Phase 2).

    Identical to `deffuant` except that a pair can only interact if they are
    connected in the graph: influence now needs BOTH social proximity (an
    edge) and opinion proximity (|x_i - x_j| < eps).

    `edges` is an (E, 2) int array. Each round samples ~N/2 edges and keeps a
    conflict-free subset (no agent appearing twice) so the update stays a set
    of simultaneous disjoint pairwise encounters, as in the complete-graph
    version.

    Convergence is tested EXACTLY rather than heuristically: DW is at a fixed
    point iff every connected pair is either already in agreement or too far
    apart to hear each other. Sparse graphs (lattices) need far more rounds
    than dense ones because influence has to diffuse hop by hop, so a
    generous max_rounds plus an exact test matters -- a heuristic
    "nothing moved lately" test stops early on sparse graphs and silently
    measures unconverged states. Returns (final_opinions, rounds_run).
    """
    rng = np.random.default_rng(rng)
    x = rng.uniform(0.0, 1.0, size=N)
    u, v = edges[:, 0], edges[:, 1]
    n_sample = max(1, N // 2)
    for t in range(max_rounds):
        pick = edges[rng.integers(0, len(edges), size=n_sample)]
        # Drop edges sharing an endpoint so the simultaneous updates commute.
        deg = np.bincount(pick.ravel(), minlength=N)
        keep = (deg[pick[:, 0]] == 1) & (deg[pick[:, 1]] == 1)
        i, j = pick[keep, 0], pick[keep, 1]
        diff = x[j] - x[i]
        step = mu * diff * (np.abs(diff) < eps)
        x[i] += step
        x[j] -= step
        if t % check_every == 0:
            d = np.abs(x[u] - x[v])
            if np.all((d < tol) | (d >= eps)):
                return x, t + 1
    return x, max_rounds


def hegselmann_krause_graph(A, eps, rng=None, max_rounds=1000, tol=1e-6):
    """Hegselmann-Krause restricted to a social network (Phase 2).

    `A` is an (N, N) boolean adjacency matrix WITH self-loops. Each agent
    moves to the mean of its graph-neighbours that are also within eps.

    The key prediction (Fortunato 2005): HK's low consensus threshold
    (~0.2) depends on averaging over MANY neighbours. On a sparse graph
    (a lattice, degree 4) the average is over so few agents that it stops
    being a strong centralising force, and HK's threshold should rise
    toward DW's. Returns (final_opinions, rounds_run).
    """
    rng = np.random.default_rng(rng)
    N = A.shape[0]
    x = rng.uniform(0.0, 1.0, size=N)
    for t in range(max_rounds):
        within = (np.abs(x[:, None] - x[None, :]) <= eps) & A
        counts = within.sum(axis=1)
        x_new = np.where(counts > 0, (within @ x) / np.maximum(counts, 1), x)
        if np.max(np.abs(x_new - x)) < tol:
            return x_new, t + 1
        x = x_new
    return x, max_rounds


def hegselmann_krause(N, eps, rng=None, max_rounds=1000, tol=1e-6):
    """Hegselmann-Krause (2002): synchronous bounded confidence on [0, 1].

    Everyone simultaneously moves to the mean of all opinions within eps of
    their own (self included). Converges in finite time to frozen clusters.
    Known result (Fortunato 2005): consensus threshold eps_c ~ 0.2 on the
    complete graph. Returns (final_opinions, rounds_run).
    """
    rng = np.random.default_rng(rng)
    x = rng.uniform(0.0, 1.0, size=N)
    for t in range(max_rounds):
        within = np.abs(x[:, None] - x[None, :]) <= eps
        x_new = (within @ x) / within.sum(axis=1)
        if np.max(np.abs(x_new - x)) < tol:
            return x_new, t + 1
        x = x_new
    return x, max_rounds
