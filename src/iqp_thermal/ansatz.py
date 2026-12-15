"""The latent-mixture ansatz  rho = sum_z p(z) U|z><z|U^dag  with  U = V_out W V_in.

* ``p(z)``  : classical FVSBN (:mod:`iqp_thermal.latent`), parameters ``bias`` and ``weights``.
* ``V_in``  : one rotation ``Ry(inp_i)`` per qubit.
* ``W``     : one layer of commuting gates, ``W = exp(-i [sum_i theta_x_i X_i + sum_bonds theta_xx_b X_i X_j])``,
              that is ``Rx(2 theta_x_i)`` on every qubit and ``Rxx(2 theta_xx_b)`` on every bond.
* ``V_out`` : ``Rz(out_i1) Ry(out_i0)`` per qubit (``Ry`` acts first).

with ``R_P(phi) = exp(-i phi P / 2)``.  This is the most general circuit of the form (single-qubit unitaries) x (commuting
X-type layer) x (single-qubit unitaries) acting on basis states: every other single-qubit angle is either a global phase of a
branch or can be absorbed into ``theta_x``.  The ``bonds`` of the entangling layer are free: they need not be the bonds of
the Hamiltonian.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Sequence

import jax.numpy as jnp
import numpy as np


class Params(NamedTuple):
    """All trainable parameters (a JAX pytree)."""

    theta_x: jnp.ndarray     # (n,)        angle of exp(-i theta X_i)
    theta_xx: jnp.ndarray    # (n_bonds,)  angle of exp(-i theta X_i X_j), in the order of Ansatz.bonds
    out: jnp.ndarray         # (n, 2)      V_out = Rz(out[:, 1]) Ry(out[:, 0])
    inp: jnp.ndarray         # (n,)        V_in = Ry(inp)
    bias: jnp.ndarray        # (n,)        FVSBN biases
    weights: jnp.ndarray     # (n, n)      FVSBN weights (strictly lower triangle is used)


@dataclass(frozen=True)
class Ansatz:
    """Layout of the circuit: number of qubits and the pairs that carry an ``Rxx`` gate."""

    n: int
    bonds: tuple = ()

    def __post_init__(self):
        bonds = tuple((int(min(i, j)), int(max(i, j))) for i, j in self.bonds)
        if any(i == j or i < 0 or j >= self.n for i, j in bonds):
            raise ValueError("every bond must join two distinct sites in range")
        if len(set(bonds)) != len(bonds):
            raise ValueError("a bond is listed twice")
        object.__setattr__(self, "n", int(self.n))
        object.__setattr__(self, "bonds", bonds)

    @classmethod
    def from_hamiltonian(cls, hamiltonian) -> "Ansatz":
        """One ``Rxx`` gate on every pair of sites coupled by the Hamiltonian (the choice made in the paper)."""
        return cls(hamiltonian.n, hamiltonian.bonds)

    @property
    def neighbours(self) -> list:
        """``neighbours[i]`` = sorted sites that share an ``Rxx`` gate with ``i``."""
        out = [set() for _ in range(self.n)]
        for i, j in self.bonds:
            out[i].add(j)
            out[j].add(i)
        return [sorted(s) for s in out]

    @property
    def num_two_qubit_gates(self) -> int:
        return len(self.bonds)

    def init_params(self, seed: int = 0, scale: float = 0.1) -> Params:
        """Small random single-qubit angles and latent parameters, all gate angles of ``W`` at zero."""
        rng = np.random.default_rng(seed)
        n = self.n
        out3 = rng.uniform(-scale, scale, (n, 3))
        inp3 = rng.uniform(-scale, scale, (n, 3))
        bias = rng.uniform(-scale, scale, n)
        weights = np.tril(rng.uniform(-scale, scale, (n, n)), -1)
        return Params(jnp.zeros(n), jnp.zeros(len(self.bonds)), jnp.asarray(out3[:, 1:]), jnp.asarray(inp3[:, 1]),
                      jnp.asarray(bias), jnp.asarray(weights))

    def check(self, params: Params) -> None:
        shapes = ((self.n,), (len(self.bonds),), (self.n, 2), (self.n,), (self.n,), (self.n, self.n))
        for name, value, shape in zip(Params._fields, params, shapes):
            if tuple(np.shape(value)) != shape:
                raise ValueError(f"{name} has shape {np.shape(value)}, expected {shape}")

    # ------------------------------------------------------------------ five-array layout used by earlier research code
    def from_legacy(self, arrays: Sequence, atol: float = 1e-12) -> Params:
        """Convert ``[theta, a_out (n, 3), a_in (n, 3), bias, weights]``.

        ``theta`` lists the ``n`` single-qubit angles and then one angle per bond in the order of ``self.bonds``; the
        three-column angle arrays are ``(Rx, Ry, Rz)`` angles with the redundant columns equal to zero.
        """
        theta, a_out, a_in, bias, weights = (np.asarray(a) for a in arrays)
        if theta.shape != (self.n + len(self.bonds),):
            raise ValueError("theta must hold n single-qubit angles followed by one angle per bond")
        if np.abs(a_out[:, 0]).max() > atol or np.abs(a_in[:, [0, 2]]).max() > atol:
            raise ValueError("parameters are not in the reduced form (redundant single-qubit angles must be zero)")
        return Params(jnp.asarray(theta[: self.n]), jnp.asarray(theta[self.n:]), jnp.asarray(a_out[:, 1:]),
                      jnp.asarray(a_in[:, 1]), jnp.asarray(bias), jnp.asarray(np.tril(weights, -1)))

    def to_legacy(self, params: Params) -> list:
        n = self.n
        a_out = np.zeros((n, 3))
        a_out[:, 1:] = np.asarray(params.out)
        a_in = np.zeros((n, 3))
        a_in[:, 1] = np.asarray(params.inp)
        theta = np.concatenate([np.asarray(params.theta_x), np.asarray(params.theta_xx)])
        return [theta, a_out, a_in, np.asarray(params.bias), np.tril(np.asarray(params.weights), -1)]


def save_params(path, ansatz: Ansatz, params: Params, **extra) -> None:
    """Write the layout, the parameters and any extra arrays or numbers to an ``.npz`` file."""
    data = {name: np.asarray(value) for name, value in zip(Params._fields, params)}
    np.savez(path, n=ansatz.n, bonds=np.asarray(ansatz.bonds, dtype=int).reshape(-1, 2), **data, **extra)


def load_params(path):
    """Inverse of :func:`save_params`: returns ``(ansatz, params, extra)``."""
    with np.load(path, allow_pickle=False) as data:
        ansatz = Ansatz(int(data["n"]), tuple(map(tuple, data["bonds"].tolist())))
        params = Params(*(jnp.asarray(data[name]) for name in Params._fields))
        extra = {k: data[k] for k in data.files if k not in Params._fields + ("n", "bonds")}
    ansatz.check(params)
    return ansatz, params, extra
