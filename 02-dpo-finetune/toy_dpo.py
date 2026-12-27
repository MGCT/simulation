"""Direct Preference Optimisation on a toy policy, by hand, offline.

A learning-scale stand-in for the spec's GPU fine-tune. It keeps the parts
of DPO that the spec says matter (the loss, the beta tether to a reference
policy, the implicit reward and length hacking) and drops the language
model.

The toy world:
- 300 prompts, each with 6 candidate responses.
- Each response has a true quality q and a length l (independent, standard
  normal). Nobody optimises length on purpose.
- The reference policy pi_ref(y|x) is a softmax over random logits.
- Preference pairs are sampled from pi_ref and labelled by a JUDGE:
      P(a preferred to b) = sigmoid(kappa * (q_a - q_b) + lam * (l_a - l_b))
  lam > 0 is a length-biased judge, like an LLM judge that likes long answers.
- The policy is tabular: one logit per (prompt, response). That is the most
  flexible model possible, so every effect below comes from the objective
  and the data, not from model capacity.

DPO loss for a pair (w preferred to l) on prompt x:
    m = beta * [(s_w - ref_w) - (s_l - ref_l)]      (log-normaliser cancels)
    loss = -log sigmoid(m)

Two regimes are studied:
- population DPO: the expected loss over ALL response pairs, weighted by how
  often pi_ref would produce them and by the judge's preference probability.
  This is the infinite-data limit. Its minimiser is the closed form
      pi*(y|x) proportional to pi_ref(y|x) * exp(r(x, y) / beta),
      r = kappa * q + lam * l  (the judge's Bradley-Terry reward),
  so beta sets how far the policy may move from the reference.
- finite data: a few sampled, judge-labelled pairs per prompt. Each pair is
  seen in one direction only, so the loss can be driven towards zero by
  growing logit gaps without limit, whatever beta is (Azar et al. 2023).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, log_softmax, softmax


@dataclass
class World:
    quality: np.ndarray   # (P, M)
    length: np.ndarray    # (P, M)
    ref: np.ndarray       # (P, M) reference logits


def make_world(n_prompts=300, n_resp=6, seed=0):
    rng = np.random.default_rng(seed)
    return World(quality=rng.normal(size=(n_prompts, n_resp)),
                 length=rng.normal(size=(n_prompts, n_resp)),
                 ref=rng.normal(0, 0.5, size=(n_prompts, n_resp)))


def judge_prob(world, x, a, b, kappa=1.5, lam=1.0):
    """Probability the judge prefers response a over b on prompt x."""
    dq = world.quality[x, a] - world.quality[x, b]
    dl = world.length[x, a] - world.length[x, b]
    return expit(kappa * dq + lam * dl)


def sample_pairs(world, pairs_per_prompt, rng, kappa=1.5, lam=1.0):
    """Sample two distinct responses from pi_ref per pair; label with the judge.
    Returns arrays (x, chosen, rejected)."""
    P, M = world.ref.shape
    p_ref = softmax(world.ref, axis=1)
    xs, ws, ls = [], [], []
    for x in range(P):
        for _ in range(pairs_per_prompt):
            a, b = rng.choice(M, size=2, replace=False, p=p_ref[x])
            if rng.random() < judge_prob(world, x, a, b, kappa, lam):
                w, l = a, b
            else:
                w, l = b, a
            xs.append(x); ws.append(w); ls.append(l)
    return np.array(xs), np.array(ws), np.array(ls)


def dpo_loss_and_grad(logits, ref, x, w, l, beta):
    """Mean DPO loss over pairs and its gradient with respect to the logits."""
    m = beta * ((logits[x, w] - ref[x, w]) - (logits[x, l] - ref[x, l]))
    loss = float(np.mean(np.logaddexp(0.0, -m)))     # -log sigmoid(m), stable
    g = -beta * expit(-m) / len(x)
    grad = np.zeros_like(logits)
    np.add.at(grad, (x, w), g)
    np.add.at(grad, (x, l), -g)
    return loss, grad


def population_loss_and_grad(logits, world, beta, kappa=1.5, lam=1.0):
    """Expected DPO loss over all ordered pairs (a, b), weighted by
    pi_ref(a) pi_ref(b) and the judge's probability of preferring a."""
    p_ref = softmax(world.ref, axis=1)
    weight = p_ref[:, :, None] * p_ref[:, None, :]                 # (P, a, b)
    pref = expit(kappa * (world.quality[:, :, None] - world.quality[:, None, :])
                 + lam * (world.length[:, :, None] - world.length[:, None, :]))
    h = logits - world.ref
    m = beta * (h[:, :, None] - h[:, None, :])                     # a chosen over b
    loss = float(np.sum(weight * pref * np.logaddexp(0.0, -m)) / len(logits))
    coef = weight * pref * (-beta * expit(-m))                     # dloss/dh_a (+), dh_b (-)
    grad = (coef.sum(axis=2) - coef.sum(axis=1)) / len(logits)
    return loss, grad


def optimum_logits(world, beta, kappa=1.5, lam=1.0):
    """Closed-form minimiser of the population DPO loss (up to a per-prompt
    constant): ref + r / beta."""
    return world.ref + (kappa * world.quality + lam * world.length) / beta


def train(logits0, loss_and_grad, steps, lr=0.05, record=None):
    """Full-batch Adam. `record(t, logits)` is called every 10 steps."""
    logits = logits0.copy()
    m1 = np.zeros_like(logits)
    m2 = np.zeros_like(logits)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, steps + 1):
        _, g = loss_and_grad(logits)
        m1 = b1 * m1 + (1 - b1) * g
        m2 = b2 * m2 + (1 - b2) * g * g
        logits -= lr * (m1 / (1 - b1**t)) / (np.sqrt(m2 / (1 - b2**t)) + eps)
        if record is not None and t % 10 == 0:
            record(t, logits)
    return logits


def train_dpo(world, pairs, beta, steps=300, lr=0.05):
    """Full-batch Adam on the tabular logits, starting from the reference."""
    x, w, l = pairs
    logits = world.ref.copy()
    m1 = np.zeros_like(logits)
    m2 = np.zeros_like(logits)
    b1, b2, eps = 0.9, 0.999, 1e-8
    history = []
    for t in range(1, steps + 1):
        loss, g = dpo_loss_and_grad(logits, world.ref, x, w, l, beta)
        m1 = b1 * m1 + (1 - b1) * g
        m2 = b2 * m2 + (1 - b2) * g * g
        logits -= lr * (m1 / (1 - b1**t)) / (np.sqrt(m2 / (1 - b2**t)) + eps)
        history.append(loss)
    return logits, history


def evaluate(world, logits, beta, heldout, kappa=1.5, lam=1.0):
    """Policy statistics relative to the reference.

    kl:               mean KL(pi || pi_ref) per prompt (nats)
    quality_gain:     E_pi[q] - E_ref[q]
    length_gain:      E_pi[l] - E_ref[l]
    judge_win_rate:   P(biased judge prefers a pi sample to a pi_ref sample)
    true_win_rate:    same with a length-blind judge (lam = 0): the
                      length-controlled evaluation the spec asks for
    heldout_accuracy: implicit reward beta*log(pi/pi_ref) ranks fresh judge-
                      labelled pairs correctly
    """
    logp, logq = log_softmax(logits, axis=1), log_softmax(world.ref, axis=1)
    p, q = np.exp(logp), np.exp(logq)
    kl = float(np.mean(np.sum(p * (logp - logq), axis=1)))

    def win(lam_eval):
        dq = world.quality[:, :, None] - world.quality[:, None, :]
        dl = world.length[:, :, None] - world.length[:, None, :]
        pref = expit(kappa * dq + lam_eval * dl)               # (P, a, b)
        return float(np.mean(np.einsum("pa,pb,pab->p", p, q, pref)))

    x, w, l = heldout
    r = beta * (logp - logq)
    # Responses never seen in training keep (numerically almost) equal
    # log-ratios; treat gaps below 1e-9 as ties so results do not depend on
    # last-bit floating-point differences between platforms.
    gap = r[x, w] - r[x, l]
    acc = float(np.mean(gap > 1e-9))
    ties = float(np.mean(np.abs(gap) <= 1e-9))
    return {
        "kl": kl,
        "quality_gain": float(np.mean(np.sum((p - q) * world.quality, axis=1))),
        "length_gain": float(np.mean(np.sum((p - q) * world.length, axis=1))),
        "judge_win_rate": win(lam),
        "true_win_rate": win(0.0),
        "heldout_accuracy": acc,
        "heldout_ties": ties,
    }


def experiment(beta, lam=1.0, pairs_per_prompt=4, seed=0, steps=300):
    world = make_world(seed=seed)
    rng = np.random.default_rng(seed + 100)
    train = sample_pairs(world, pairs_per_prompt, rng, lam=lam)
    held = sample_pairs(world, pairs_per_prompt, rng, lam=lam)
    logits, hist = train_dpo(world, train, beta, steps=steps)
    out = evaluate(world, logits, beta, held, lam=lam)
    out["final_loss"] = hist[-1]
    return out
