"""Expectation values in the trained state, from the same closed form as the energy (no sampling of the circuit).

``<O> = E_z[<z|U^dag O U|z>]`` for any one- or two-qubit Pauli operator ``O``; the average over latent draws is the only
source of statistical error.  The spin-glass susceptibility needs squares of correlators, which are estimated without bias
from independent batches of draws.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from . import latent
from .ansatz import Ansatz, Params
from .energy import EnergyModel
from .hamiltonian import SpinHamiltonian


class TermAverager:
    """Latent averages of a fixed list of one- and two-qubit Pauli operators.

    ``operators`` is a list of ``{site: "X" | "Y" | "Z"}``.  ``mean(params, z)`` returns the average of every operator over
    the bitstrings ``z``; the bitstrings are processed ``sub_batch`` at a time to bound the memory.
    """

    def __init__(self, ansatz: Ansatz, operators, sub_batch: int = 16):
        self.ansatz, self.sub_batch = ansatz, int(sub_batch)
        self.model = EnergyModel(SpinHamiltonian(ansatz.n, [(1.0, op) for op in operators]), ansatz)
        n, model = ansatz.n, self.model

        @jax.jit
        def mean(params, z):
            chunks = z.reshape(-1, self.sub_batch, n)
            return jnp.mean(jax.lax.map(lambda c: jnp.mean(model._per_term(params, c), axis=0), chunks), axis=0)

        self._mean = mean

    def mean(self, params: Params, z) -> np.ndarray:
        if z.shape[0] % self.sub_batch:
            raise ValueError("the number of bitstrings must be a multiple of sub_batch")
        return np.asarray(self._mean(params, z))

    def sample_mean(self, params: Params, key, num: int) -> np.ndarray:
        return self.mean(params, latent.sample(params.bias, params.weights, num, key))


def expectation_values(ansatz: Ansatz, params: Params, operators, key, groups: int = 16, batch: int = 256):
    """Mean and standard error of ``<O>`` for each operator, from ``groups`` independent batches of latent draws."""
    averager = TermAverager(ansatz, operators)
    values = np.stack([averager.sample_mean(params, k, batch) for k in jax.random.split(key, groups)])
    return values.mean(0), values.std(0, ddof=1) / np.sqrt(groups)


class ZCorrelations:
    """``<Z_i>`` and ``<Z_i Z_j>`` for all sites and pairs, and the connected spin-glass susceptibility

        chi_SG = (1 / n) sum_{i, j} (<Z_i Z_j> - <Z_i><Z_j>)^2      (the terms i = j are included).

    Construct once per ansatz layout and reuse (the kernel is compiled on first use).
    """

    def __init__(self, ansatz: Ansatz, sub_batch: int = 16):
        n = ansatz.n
        self.n = n
        self.pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        operators = [{i: "Z"} for i in range(n)] + [{i: "Z", j: "Z"} for i, j in self.pairs]
        self._averager = TermAverager(ansatz, operators, sub_batch)

    def _unpack(self, values):
        n = self.n
        correlation = np.eye(n)
        rows, cols = zip(*self.pairs) if self.pairs else ((), ())
        correlation[list(rows), list(cols)] = values[n:]
        correlation[list(cols), list(rows)] = values[n:]
        return values[:n], correlation

    def moments(self, params: Params, key, num: int = 4096):
        """``(magnetization, correlation)`` = ``<Z_i>`` and the matrix ``<Z_i Z_j>`` from ``num`` latent draws."""
        return self._unpack(self._averager.sample_mean(params, key, num))

    def susceptibility(self, params: Params, key, batch: int = 256, repeats: int = 12) -> dict:
        """Unbiased ``chi_SG`` with its standard error.

        Each repeat uses six independent batches: ``C1 = R0 - sym(m1 m2^T)``, ``C2 = R3 - sym(m4 m5^T)`` and
        ``chi = sum(C1 * C2) / n``.  Independence removes the bias of squaring a noisy estimate.
        """
        groups, unconnected, banks = [], [], []
        for _ in range(repeats):
            m, r = [], []
            for _ in range(6):
                key, sub = jax.random.split(key)
                values = self._averager.sample_mean(params, sub, batch)
                banks.append(values)
                mi, ri = self._unpack(values)
                m.append(mi)
                r.append(ri)
            c1 = r[0] - (np.outer(m[1], m[2]) + np.outer(m[2], m[1])) / 2
            c2 = r[3] - (np.outer(m[4], m[5]) + np.outer(m[5], m[4])) / 2
            groups.append(np.sum(c1 * c2) / self.n)
            unconnected.append(np.sum(r[0] * r[3]) / self.n)
        magnetization, correlation = self._unpack(np.mean(banks, axis=0))
        sem = float(np.std(groups, ddof=1) / np.sqrt(repeats)) if repeats > 1 else float("nan")
        return dict(chi=float(np.mean(groups)), chi_sem=sem, chi_unconnected=float(np.mean(unconnected)),
                    magnetization=magnetization, correlation=correlation,
                    covariance=correlation - np.outer(magnetization, magnetization), draws=6 * batch * repeats)
