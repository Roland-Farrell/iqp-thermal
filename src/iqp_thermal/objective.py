"""The variational free energy ``F = <H> - S / beta`` and its stochastic gradient.

Because the branch states ``U|z>`` are orthonormal, the entropy of ``rho`` is the Shannon entropy of the latent distribution
``p(z)``, so ``F = E_z[e(z) + log p(z) / beta]`` with the closed-form branch energy ``e(z)``.  ``F`` is an upper bound on the
exact free energy for any parameters.

The gradient with respect to the circuit parameters is the plain derivative of ``e(z)``; the gradient with respect to the
latent parameters is a score-function estimator with a leave-one-out baseline (unbiased for independent draws).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from . import latent
from .ansatz import Params
from .energy import EnergyModel


def make_loss(model: EnergyModel, separable: bool = False):
    """Return ``loss(params, z, beta) -> (surrogate, (F, E, S))``.

    ``z`` holds independent draws from the latent distribution at ``params`` (at least two).  The gradient of ``surrogate``
    is an unbiased estimate of the gradient of ``F``; ``F``, ``E`` and ``S`` are the batch estimates.  With
    ``separable=True`` the cheaper product-state energy is used, which is only valid while ``theta_xx`` is zero.
    """
    energy = model.per_string_separable if separable else model.per_string

    def loss(params: Params, z, beta):
        e = energy(params, z)
        logp = latent.log_prob(params.bias, params.weights, z)
        reward = beta * e + logp
        num = z.shape[0]
        centred = jax.lax.stop_gradient((reward - jnp.mean(reward)) * num / (num - 1))
        surrogate = (jnp.mean(beta * e) + jnp.mean(centred * logp)) / beta
        return surrogate, (jnp.mean(reward) / beta, jnp.mean(e), -jnp.mean(logp))

    return loss


def make_evaluator(model: EnergyModel, batch: int = 1024):
    """Return a compiled ``draws(params, beta, key) -> [F, E, S]`` from ``batch`` fresh latent draws."""

    @jax.jit
    def draws(params: Params, beta, key):
        z = latent.sample(params.bias, params.weights, batch, key)
        e = model.per_string(params, z)
        logp = latent.log_prob(params.bias, params.weights, z)
        return jnp.stack([jnp.mean(e + logp / beta), jnp.mean(e), -jnp.mean(logp)])

    return draws


def exact_free_energy(model: EnergyModel, params: Params, beta: float) -> dict:
    """``F``, ``E`` and ``S`` of the ansatz by enumerating all ``2^n`` latent bitstrings (small ``n`` only)."""
    z = jnp.asarray(latent.all_bitstrings(model.n))
    logp = latent.log_prob(params.bias, params.weights, z)
    p = jnp.exp(logp)
    e = model.per_string(params, z)
    energy, entropy = float(jnp.sum(p * e)), float(-jnp.sum(p * logp))
    return dict(F=energy - entropy / beta, F_sem=0.0, E=energy, S=entropy, draws=2 ** model.n)


def evaluate(model: EnergyModel, params: Params, beta: float, key, groups: int = 16, batch: int = 1024,
             exact_up_to: int = 0, evaluator=None) -> dict:
    """Independent estimate of ``F``, ``E``, ``S`` from ``groups * batch`` latent draws.

    ``F_sem`` is the standard error over the groups.  If ``model.n <= exact_up_to`` the latent distribution is enumerated
    instead and the result is exact.
    """
    if model.n <= exact_up_to:
        return exact_free_energy(model, params, beta)
    evaluator = make_evaluator(model, batch) if evaluator is None else evaluator
    values = np.asarray([evaluator(params, beta, k) for k in jax.random.split(key, groups)])
    if not np.all(np.isfinite(values)):
        raise FloatingPointError("non-finite free-energy evaluation")
    sem = float(values[:, 0].std(ddof=1) / np.sqrt(groups)) if groups > 1 else float("nan")
    return dict(F=float(values[:, 0].mean()), F_sem=sem, E=float(values[:, 1].mean()), S=float(values[:, 2].mean()),
                draws=batch * groups)
