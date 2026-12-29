"""Small CPU-trained models for behaviour prediction, in NumPy.

These are a stand-in for fine-tuning a language model, NOT a fine-tuned
language model: the point is to see how the training objective and the way
a prediction is read out (one best guess, or a sample) move a model along
the accuracy-versus-distribution frontier that `eval_harness.py` measures.

Models
------
- ``Ridge``: linear regression on the numeric response (squared error),
  read out as the rounded prediction. The analogue of training a model to
  be individually accurate.
- ``Softmax``: multinomial logistic regression over the seven response
  options, trained with cross-entropy (a proper scoring rule, so its
  probabilities are calibrated if the model is flexible enough), or with a
  cell-histogram objective (below), or a mix of both.
- ``MLP``: one hidden layer (tanh) with a softmax output, trained with Adam
  on cross-entropy, either early-stopped on validation loss or run to
  convergence without regularisation (which makes it over-confident).
- ``temperature``: temperature scaling (Guo et al. 2017): divide the logits
  by one scalar T fitted on validation cross-entropy.

Cell-histogram objective
------------------------
Cross-entropy between each (study, condition) cell's observed response
histogram h_c and the average predicted distribution q_c over the cell's
participants, weighted by cell size. It only asks the model to get each
cell's distribution right, not any individual's answer.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, minimize_scalar

K = 7


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(p, y):
    """Mean negative log-likelihood; y holds categories 0..K-1."""
    return float(-np.mean(np.log(np.maximum(p[np.arange(len(y)), y], 1e-300))))


# ------------------------------------------------------------------ models

class Ridge:
    """Squared-error regression on the response value, read out rounded."""

    def __init__(self, l2=1.0):
        self.l2 = l2

    def fit(self, X, y):
        Xb = np.column_stack([np.ones(len(X)), X])
        reg = self.l2 * np.eye(Xb.shape[1])
        reg[0, 0] = 0.0
        self.w = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ (y + 1.0))
        return self

    def predict_value(self, X):
        return np.column_stack([np.ones(len(X)), X]) @ self.w

    def point(self, X):
        return np.clip(np.round(self.predict_value(X)), 1, K).astype(int)


class Softmax:
    """Multinomial logistic regression with L2, fitted by L-BFGS with an
    analytic gradient. `hist_weight` mixes in the cell-histogram objective:
    loss = (1 - w) * cross-entropy + w * cell-histogram loss (per rating)."""

    def __init__(self, l2=1e-3, hist_weight=0.0):
        self.l2, self.hist_weight = l2, hist_weight

    def logits(self, X, theta=None):
        theta = self.theta if theta is None else theta
        d = X.shape[1]
        W = theta[:d * K].reshape(d, K)
        b = theta[d * K:]
        return X @ W + b

    def _loss_grad(self, theta, X, y, cells):
        n, d = X.shape
        p = softmax(self.logits(X, theta))
        g_z = np.zeros_like(p)
        loss = 0.0
        w = self.hist_weight
        if w < 1.0:
            loss += (1 - w) * cross_entropy(p, y)
            onehot = np.eye(K)[y]
            g_z += (1 - w) * (p - onehot) / n
        if w > 0.0:
            # cells: integer cell id per row. q_c = mean of p over the cell.
            n_cell = np.bincount(cells)
            q = np.zeros((len(n_cell), K))
            np.add.at(q, cells, p)
            q /= n_cell[:, None]
            h = np.zeros((len(n_cell), K))
            np.add.at(h, (cells, y), 1.0)
            h /= n_cell[:, None]
            loss += w * float(-(n_cell[:, None] * h * np.log(np.maximum(q, 1e-300))).sum() / n)
            # d loss / d p_ik = -h_ck / (q_ck n); then through the softmax.
            r = h[cells] / np.maximum(q[cells], 1e-300)
            g_z += w * (-p * (r - (r * p).sum(axis=1, keepdims=True))) / n
        W = theta[:d * K]
        loss += 0.5 * self.l2 * float(W @ W)
        grad = np.concatenate([(X.T @ g_z).ravel() + self.l2 * W, g_z.sum(axis=0)])
        return loss, grad

    def fit(self, X, y, cells=None):
        theta0 = np.zeros(X.shape[1] * K + K)
        res = minimize(self._loss_grad, theta0, args=(X, y, cells), jac=True,
                       method="L-BFGS-B", options={"maxiter": 2000})
        self.theta = res.x
        return self

    def proba(self, X, T=1.0):
        return softmax(self.logits(X) / T)


class MLP:
    """One hidden tanh layer, softmax output, full-batch Adam on cross-entropy.

    early_stop=True keeps the weights with the lowest validation loss;
    otherwise the network trains for all `epochs` with no weight decay."""

    def __init__(self, hidden=32, epochs=3000, lr=0.01, weight_decay=0.0, early_stop=True,
                 seed=0):
        self.hidden, self.epochs, self.lr = hidden, epochs, lr
        self.weight_decay, self.early_stop, self.seed = weight_decay, early_stop, seed

    def _forward(self, X, params):
        W1, b1, W2, b2 = params
        h = np.tanh(X @ W1 + b1)
        return h, h @ W2 + b2

    def logits(self, X):
        return self._forward(X, self.params)[1]

    def fit(self, X, y, X_val=None, y_val=None):
        rng = np.random.default_rng(self.seed)
        d, H = X.shape[1], self.hidden
        params = [rng.normal(0, 1 / np.sqrt(d), (d, H)), np.zeros(H),
                  rng.normal(0, 1 / np.sqrt(H), (H, K)), np.zeros(K)]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        onehot = np.eye(K)[y]
        best, best_params, self.history = np.inf, None, []
        b1, b2, eps = 0.9, 0.999, 1e-8
        for t in range(1, self.epochs + 1):
            h, z = self._forward(X, params)
            p = softmax(z)
            g_z = (p - onehot) / len(y)
            g_W2 = h.T @ g_z + self.weight_decay * params[2]
            g_b2 = g_z.sum(0)
            g_h = (g_z @ params[2].T) * (1 - h ** 2)
            g_W1 = X.T @ g_h + self.weight_decay * params[0]
            g_b1 = g_h.sum(0)
            for i, g in enumerate((g_W1, g_b1, g_W2, g_b2)):
                m[i] = b1 * m[i] + (1 - b1) * g
                v[i] = b2 * v[i] + (1 - b2) * g * g
                params[i] = params[i] - self.lr * (m[i] / (1 - b1 ** t)) / (
                    np.sqrt(v[i] / (1 - b2 ** t)) + eps)
            if X_val is not None and (t % 10 == 0 or t == self.epochs):
                val = cross_entropy(softmax(self._forward(X_val, params)[1]), y_val)
                self.history.append((t, val))
                if val < best:
                    best, best_params = val, [p.copy() for p in params]
        self.params = best_params if (self.early_stop and best_params is not None) else params
        return self

    def proba(self, X, T=1.0):
        return softmax(self.logits(X) / T)


def fit_temperature(logits, y):
    """Scalar T > 0 minimising cross-entropy of softmax(logits / T)."""
    res = minimize_scalar(lambda lt: cross_entropy(softmax(logits / np.exp(lt)), y),
                          bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(res.x))


# --------------------------------------------------------------- read-outs

def median_category(p):
    """Median of each predictive distribution (minimises expected absolute
    error, which is what the harness's accuracy rewards), as 1..K."""
    return 1 + (np.cumsum(p, axis=1) < 0.5).sum(axis=1)


def sample_category(p, rng, T=1.0):
    """One draw per row from p sharpened (T < 1) or flattened (T > 1)."""
    q = np.maximum(p, 1e-300) ** (1.0 / T)
    q /= q.sum(axis=1, keepdims=True)
    return 1 + (rng.random(len(q))[:, None] > np.cumsum(q, axis=1)[:, :-1]).sum(axis=1)


# ---------------------------------------------------------------- scoring

def score(cells, study, y_true, y_pred, lo=None, hi=None):
    """Accuracy and W1 exactly as eval_harness.py defines them, vectorised.

    cells: cell id per row; study: study id per row; responses 1..K.
    accuracy = 1 - |pred - true| / (max - min of the true cell), averaged
    within cell, then within study, then across studies; W1 between the
    true and predicted response distributions of each cell, standardised by
    the true cell's range, averaged within study then across studies."""
    n_cell = cells.max() + 1
    if lo is None:
        lo = np.full(n_cell, np.inf)
        hi = np.full(n_cell, -np.inf)
        np.minimum.at(lo, cells, y_true)
        np.maximum.at(hi, cells, y_true)
    span = np.maximum(hi - lo, 1e-9)
    acc_row = 1 - np.abs(y_true - y_pred) / span[cells]
    acc_cell = np.bincount(cells, weights=acc_row) / np.bincount(cells)
    ht = np.zeros((n_cell, K))
    hp = np.zeros((n_cell, K))
    np.add.at(ht, (cells, y_true - 1), 1.0)
    np.add.at(hp, (cells, y_pred - 1), 1.0)
    ht /= ht.sum(1, keepdims=True)
    hp /= hp.sum(1, keepdims=True)
    w1_cell = np.abs(np.cumsum(ht - hp, axis=1)[:, :-1]).sum(axis=1) / span
    cell_study = np.zeros(n_cell, dtype=int)
    cell_study[cells] = study
    def per_study(v):
        return float(np.mean([v[cell_study == s].mean() for s in np.unique(cell_study)]))
    return {"accuracy": per_study(acc_cell), "wasserstein": per_study(w1_cell)}


def expected_score(cells, study, y_true, probs):
    """The same two metrics in expectation over sampling at T = 1, computed
    exactly from the probabilities instead of from one draw: expected
    accuracy uses sum_k p_k |k - y|, and W1 compares the true histogram with
    the cell's average predicted distribution (the sampling distribution of
    the cell's predicted histogram has this mean; W1 of one finite sample
    is slightly larger because of sampling noise)."""
    n_cell = cells.max() + 1
    lo = np.full(n_cell, np.inf)
    hi = np.full(n_cell, -np.inf)
    np.minimum.at(lo, cells, y_true)
    np.maximum.at(hi, cells, y_true)
    span = np.maximum(hi - lo, 1e-9)
    ks = np.arange(1, K + 1)
    acc_row = 1 - (probs * np.abs(ks[None, :] - y_true[:, None])).sum(1) / span[cells]
    acc_cell = np.bincount(cells, weights=acc_row) / np.bincount(cells)
    ht = np.zeros((n_cell, K))
    hp = np.zeros((n_cell, K))
    np.add.at(ht, (cells, y_true - 1), 1.0)
    np.add.at(hp, cells, probs)
    ht /= ht.sum(1, keepdims=True)
    hp /= hp.sum(1, keepdims=True)
    w1_cell = np.abs(np.cumsum(ht - hp, axis=1)[:, :-1]).sum(axis=1) / span
    cell_study = np.zeros(n_cell, dtype=int)
    cell_study[cells] = study
    def per_study(v):
        return float(np.mean([v[cell_study == s].mean() for s in np.unique(cell_study)]))
    return {"accuracy": per_study(acc_cell), "wasserstein": per_study(w1_cell)}
