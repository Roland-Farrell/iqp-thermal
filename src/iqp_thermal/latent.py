"""The classical latent distribution: a fully visible sigmoid belief network (FVSBN).

``p(z) = prod_i p(z_i | z_1, ..., z_{i-1})`` with ``p(z_i = 1 | z_<i) = sigmoid(bias_i + sum_{j<i} weights_ij z_j)``.
Only the strictly lower triangle of ``weights`` is used.  Drawing a bitstring is exact (one bit at a time) and costs O(n^2).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


def _strict_lower(weights):
    n = weights.shape[0]
    return weights * jnp.tril(jnp.ones((n, n)), -1)


def sample(bias, weights, num: int, key):
    """``num`` independent bitstrings, integer array of shape ``(num, n)`` with entries 0 / 1."""
    n = bias.shape[0]
    lower = _strict_lower(weights)
    keys = jax.random.split(key, n)

    def body(i, z):
        prob = jax.nn.sigmoid(bias[i] + z @ lower[i])
        u = jax.random.uniform(keys[i], (num,))
        return z.at[:, i].set((u < prob).astype(z.dtype))

    return jax.lax.fori_loop(0, n, body, jnp.zeros((num, n))).astype(int)


def log_prob(bias, weights, z):
    """``log p(z)`` for each row of ``z`` (shape ``(num, n)``)."""
    z = z.astype(bias.dtype)
    logits = bias[None, :] + z @ _strict_lower(weights).T
    return jnp.sum(z * jax.nn.log_sigmoid(logits) + (1 - z) * jax.nn.log_sigmoid(-logits), axis=1)


def all_bitstrings(n: int) -> np.ndarray:
    """All ``2^n`` bitstrings, row ``k`` = binary digits of ``k`` with site 0 the most significant bit."""
    if n > 20:
        raise ValueError("enumeration is meant for n <= 20")
    return ((np.arange(2 ** n)[:, None] >> np.arange(n)[::-1]) & 1).astype(int)
