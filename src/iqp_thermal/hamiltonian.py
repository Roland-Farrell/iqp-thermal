"""Spin Hamiltonians built from one- and two-qubit Pauli terms.

Only terms that act on one or two qubits are supported.  This is the class of Hamiltonians for which the energy of the ansatz
has the closed form implemented in :mod:`iqp_thermal.energy`; a term on three or more qubits raises ``ValueError``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np

PAULIS = ("X", "Y", "Z")
_MATRICES = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}


@dataclass(frozen=True)
class Term:
    """``coefficient`` times a Pauli operator on one or two sites (``sites`` increasing, ``paulis`` aligned with it)."""

    coefficient: float
    sites: tuple
    paulis: tuple


def _as_term(n: int, coefficient, operator) -> Term:
    if isinstance(operator, str):
        if len(operator) != n:
            raise ValueError(f"Pauli string {operator!r} must have one letter per qubit ({n})")
        operator = {q: p for q, p in enumerate(operator) if p != "I"}
    if isinstance(operator, Mapping):
        items = sorted((int(q), str(p)) for q, p in operator.items())
    else:
        items = sorted((int(q), str(p)) for q, p in operator)
    sites = tuple(q for q, _ in items)
    paulis = tuple(p for _, p in items)
    if len(set(sites)) != len(sites):
        raise ValueError(f"a term names the same site twice: {sites}")
    if not 1 <= len(sites) <= 2:
        raise ValueError(
            f"a term acts on {len(sites)} qubits; only one- and two-qubit Pauli terms are supported")
    if any(q < 0 or q >= n for q in sites):
        raise ValueError(f"site out of range in term on {sites} (n = {n})")
    if any(p not in PAULIS for p in paulis):
        raise ValueError(f"unknown Pauli letter in {paulis}; use X, Y or Z")
    coefficient = float(np.real_if_close(coefficient))
    return Term(coefficient, sites, paulis)


class SpinHamiltonian:
    """A real linear combination of one- and two-qubit Pauli operators on ``n`` qubits.

    Parameters
    ----------
    n : number of qubits.
    terms : iterable of ``(coefficient, operator)``.  ``operator`` is a mapping ``{site: "X" | "Y" | "Z"}`` (or an iterable of
        ``(site, letter)`` pairs) naming one or two sites, or a Pauli string with one letter per qubit such as ``"IZZI"``.

    Qubit 0 is the leftmost factor of every tensor product (most significant bit of a basis-state index).
    """

    def __init__(self, n: int, terms: Iterable):
        self.n = int(n)
        if self.n < 1:
            raise ValueError("n must be positive")
        self.terms = tuple(_as_term(self.n, c, op) for c, op in terms)
        if not self.terms:
            raise ValueError("the Hamiltonian has no terms")

    # ------------------------------------------------------------------ constructors
    @classmethod
    def ising(cls, n: int, bonds: Sequence, couplings, hx=0.0, hz=0.0) -> "SpinHamiltonian":
        """``sum_b J_b Z_i Z_j + sum_i hx_i X_i + sum_i hz_i Z_i``.

        ``couplings``, ``hx`` and ``hz`` are scalars or arrays (one entry per bond / per site).  Note the sign: a transverse
        field written as ``-h sum_i X_i`` is ``hx = -h``.
        """
        return cls.xyz(n, bonds, jz=couplings, hx=hx, hz=hz)

    @classmethod
    def xyz(cls, n: int, bonds: Sequence, jx=0.0, jy=0.0, jz=0.0, hx=0.0, hy=0.0, hz=0.0) -> "SpinHamiltonian":
        """``sum_b (jx X_i X_j + jy Y_i Y_j + jz Z_i Z_j) + sum_i (hx X_i + hy Y_i + hz Z_i)``; zero entries are dropped."""
        bonds = [(int(i), int(j)) for i, j in bonds]
        terms = []
        for letter, value in (("X", jx), ("Y", jy), ("Z", jz)):
            values = np.broadcast_to(np.asarray(value, dtype=float), (len(bonds),))
            terms += [(v, {i: letter, j: letter}) for (i, j), v in zip(bonds, values) if v != 0.0]
        for letter, value in (("X", hx), ("Y", hy), ("Z", hz)):
            values = np.broadcast_to(np.asarray(value, dtype=float), (n,))
            terms += [(v, {i: letter}) for i, v in enumerate(values) if v != 0.0]
        return cls(n, terms)

    # ------------------------------------------------------------------ properties
    @property
    def bonds(self) -> tuple:
        """Pairs of sites that share a two-qubit term, each once, in order of first appearance."""
        seen = dict.fromkeys(t.sites for t in self.terms if len(t.sites) == 2)
        return tuple(seen)

    def __len__(self) -> int:
        return len(self.terms)

    def __repr__(self) -> str:
        two = sum(len(t.sites) == 2 for t in self.terms)
        return f"SpinHamiltonian(n={self.n}, two-qubit terms={two}, one-qubit terms={len(self.terms) - two})"

    def dense(self) -> np.ndarray:
        """The ``2^n x 2^n`` matrix (small ``n`` only)."""
        if self.n > 14:
            raise ValueError("dense() is meant for n <= 14")
        dim = 2 ** self.n
        out = np.zeros((dim, dim), dtype=complex)
        for term in self.terms:
            out += term.coefficient * pauli_matrix(self.n, dict(zip(term.sites, term.paulis)))
        return out


def pauli_matrix(n: int, operator: Mapping) -> np.ndarray:
    """Dense matrix of a Pauli operator ``{site: letter}`` on ``n`` qubits (qubit 0 leftmost)."""
    out = np.array([[1.0 + 0j]])
    for q in range(n):
        out = np.kron(out, _MATRICES[operator.get(q, "I")])
    return out
