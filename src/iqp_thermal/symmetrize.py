"""Entropy gained by symmetrizing a trained state (optional; not used in training).

If the Hamiltonian is invariant under a group ``G`` of site permutations (and possibly the global spin flip
``prod_i X_i``), the symmetrized state ``rho_G = (1/|G|) sum_g g rho g^dag`` has the same energy as ``rho`` and an entropy
larger by ``Delta S >= 0``, so its free energy is lower.  On hardware ``rho_G`` costs nothing extra: apply a random group
element to each shot (relabel the qubits, and flip every measured bit for the spin flip).

``Delta S`` is the Holevo information of the ensemble ``{g rho g^dag}`` and cannot be computed at scale, but it is bounded
from below by the same quantity for a patch ``R`` of a few spins,

    Delta S >= S(mean_g sigma_g) - mean_g S(sigma_g),        sigma_g = reduced state of rho on the image of R under g,

which needs only reduced states of the ansatz on small patches.  Those are available in closed form: the state of ``U|z>``
on a patch depends only on the latent bits on the patch and on its neighbours in the gate graph.

:func:`symmetrization_gain` returns a statistically safe estimate: the patch states of one batch of latent draws define a
witness operator, and an independent batch evaluates it.  The expectation of the result is a lower bound on the patch
quantity above for any witness, so sampling noise in the reference cannot produce a spurious gain.
"""
from __future__ import annotations

import itertools

import jax
import jax.numpy as jnp
import numpy as np

from . import latent
from .ansatz import Ansatz, Params

_HADAMARD = jnp.array([[1.0, 1.0], [1.0, -1.0]]) / jnp.sqrt(2.0)
_X = jnp.array([[0, 1], [1, 0]], dtype=complex)
_Y = jnp.array([[0, -1j], [1j, 0]])
_Z = jnp.array([[1, 0], [0, -1]], dtype=complex)
_I = jnp.eye(2, dtype=complex)


def ring_patches(n: int, r: int) -> list:
    """The ``n`` translates of ``r`` consecutive sites on a ring."""
    return [[(q + t) % n for q in range(r)] for t in range(n)]


def torus_patches(lx: int, ly: int, block) -> list:
    """All translates of ``block`` (a list of ``(x, y)`` offsets) on an ``lx`` by ``ly`` torus with site ``x + lx * y``."""
    site = lambda x, y: (x % lx) + lx * (y % ly)
    return [[site(x + tx, y + ty) for x, y in block] for ty in range(ly) for tx in range(lx)]


def _rotation(matrix, angle):
    return jnp.cos(angle / 2) * _I - 1j * jnp.sin(angle / 2) * matrix


class PatchStates:
    """Reduced states of the ansatz on a list of patches of equal size.

    ``patches[t]`` lists the sites of patch ``t``; position ``k`` of every patch is identified with position ``k`` of the
    first one (this fixes how the group element relabels the sites).  All patches must have the same number of neighbours
    outside the patch in the gate graph, which holds for the translates of a patch on a lattice.
    """

    def __init__(self, ansatz: Ansatz, patches, table_max: int = 1024):
        self.ansatz, self.n = ansatz, ansatz.n
        patches = [[int(q) for q in patch] for patch in patches]
        r = len(patches[0])
        if any(len(p) != r or len(set(p)) != r for p in patches):
            raise ValueError("every patch must list the same number of distinct sites")
        nb = ansatz.neighbours
        outside = [sorted(set().union(*[set(nb[q]) for q in patch]) - set(patch)) for patch in patches]
        if len({len(o) for o in outside}) != 1:
            raise ValueError("the patches must all have the same number of outside neighbours in the gate graph")
        self.r, self.num, self.j = r, len(patches), len(outside[0])
        self.dim = 2 ** r
        self._patch = jnp.asarray(patches, dtype=int)
        self._outside = jnp.asarray(outside, dtype=int).reshape(self.num, self.j)
        self._bits = jnp.asarray(list(itertools.product([0, 1], repeat=r)), dtype=int)
        self._spins = 1 - 2 * self._bits
        self._patterns = jnp.asarray(list(itertools.product([0, 1], repeat=r + self.j)), dtype=int)
        self._pow_r = jnp.asarray(2 ** np.arange(r - 1, -1, -1), dtype=int)
        self._pow_o = jnp.asarray(2 ** np.arange(self.j - 1, -1, -1), dtype=int)
        self._bond_i = jnp.asarray([b[0] for b in ansatz.bonds], dtype=int)
        self._bond_j = jnp.asarray([b[1] for b in ansatz.bonds], dtype=int)
        # The patch state depends only on the r + j latent bits in its light cone.  With few such patterns a table over
        # the patterns is built once and looked up; otherwise the state is computed for every draw.
        self.use_table = 2 ** (r + self.j) <= table_max
        self.mean_states = jax.jit(self._mean_states)
        self.witness_values = jax.jit(self._witness_values)

    def _pieces(self, params: Params):
        table = jnp.zeros((self.n, self.n)).at[self._bond_i, self._bond_j].set(params.theta_xx)
        v_in = jax.vmap(lambda b: _rotation(_Y, b))(params.inp)
        v_out = jax.vmap(lambda o: _rotation(_Z, o[1]) @ _rotation(_Y, o[0]))(params.out)
        amplitudes = jnp.swapaxes(_HADAMARD @ v_in, 1, 2)              # [site, z bit, x bit] = <x|V_in|z>
        return params.theta_x, table + table.T, amplitudes, v_out @ _HADAMARD

    def _conditional(self, pieces, patch, outside, z_patch, z_outside):
        """``(batch, dim, dim)``: reduced state of ``W V_in|z>`` on the patch, in the X basis (before ``V_out``)."""
        th1, th2, amplitudes, _ = pieces
        inner = th2[patch[:, None], patch[None, :]]
        angle = self._spins @ th1[patch] + 0.5 * jnp.einsum("ai,ij,aj->a", self._spins, inner, self._spins)
        phase = jnp.exp(-1j * (angle[:, None] - angle[None, :]))
        amp = jnp.prod(amplitudes[patch[None, :, None], z_patch[:, :, None], self._bits.T[None, :, :]], axis=1)
        rho = amp[:, :, None] * amp[:, None, :].conj() * phase
        if self.j == 0:
            return rho
        field = (self._spins @ th2[patch[:, None], outside[None, :]]).T            # (j, dim)
        delta = field[:, :, None] - field[:, None, :]
        a = amplitudes[outside[None, :], z_outside]                                 # (batch, j, 2)
        m = jnp.abs(a[..., 0]) ** 2 - jnp.abs(a[..., 1]) ** 2                       # <X> of the outside spins

        def step(current, value):
            c, s, mj = value
            return current * (c[None] - 1j * mj[:, None, None] * s[None]), None

        rho, _ = jax.lax.scan(step, rho, (jnp.cos(delta), jnp.sin(delta), m.T))
        return rho

    def _basis_change(self, rotations, patch):
        out = jnp.ones((1, 1), dtype=complex)
        for position in range(self.r):
            out = jnp.kron(out, rotations[patch[position]])
        return out

    def _index(self, z, patch, outside):
        return (z[:, patch] @ self._pow_r) * (2 ** self.j) + z[:, outside] @ self._pow_o

    def _mean_states(self, params: Params, z, weights=None):
        """``(patches, dim, dim)``: patch states averaged over the bitstrings ``z`` (computational basis)."""
        pieces = self._pieces(params)
        w = jnp.full(z.shape[0], 1.0 / z.shape[0]) if weights is None else weights

        def one(args):
            patch, outside = args
            if self.use_table:
                frequency = jnp.zeros(self._patterns.shape[0]).at[self._index(z, patch, outside)].add(w)
                table = self._conditional(pieces, patch, outside, self._patterns[:, : self.r], self._patterns[:, self.r:])
                mean = jnp.einsum("c,cij->ij", frequency, table)
            else:
                mean = jnp.einsum("b,bij->ij", w, self._conditional(pieces, patch, outside, z[:, patch], z[:, outside]))
            rotation = self._basis_change(pieces[3], patch)
            return rotation @ mean @ rotation.conj().T

        return jax.lax.map(one, (self._patch, self._outside))

    def _witness_values(self, params: Params, z, witness):
        """``(batch,)``: for each bitstring, the mean over patches of ``Tr[rho_patch(z) witness_patch]``."""
        pieces = self._pieces(params)

        def one(args):
            patch, outside, w = args
            rotation = self._basis_change(pieces[3], patch)
            rotated = rotation.conj().T @ w @ rotation
            if self.use_table:
                table = self._conditional(pieces, patch, outside, self._patterns[:, : self.r], self._patterns[:, self.r:])
                return jnp.einsum("cij,ji->c", table, rotated).real[self._index(z, patch, outside)]
            return jnp.einsum("bij,ji->b", self._conditional(pieces, patch, outside, z[:, patch], z[:, outside]),
                              rotated).real

        return jnp.mean(jax.lax.map(one, (self._patch, self._outside, witness)), axis=0)


def _log_matrix(matrix):
    values, vectors = np.linalg.eigh(matrix)
    if values.min() <= 0:
        raise ValueError("reference state must be strictly positive")
    return (vectors * np.log(values)) @ vectors.conj().T


def entropy(matrix) -> float:
    """Von Neumann entropy (natural logarithm)."""
    values = np.linalg.eigvalsh((matrix + matrix.conj().T) / 2)
    values = values[values > 1e-15]
    return float(-np.sum(values * np.log(values)))


def patch_bound(states, flip: bool = True) -> float:
    """``S(mean_g sigma_g) - mean_g S(sigma_g)`` for patch states ``states[g]``; with ``flip`` the group also contains
    every element combined with the global spin flip."""
    states = np.asarray(states)
    mean = states.mean(0)
    if flip:
        mean = (mean + mean[::-1, ::-1]) / 2
    return entropy(mean) - float(np.mean([entropy(s) for s in states]))


def group_witness(states, flip: bool = True, eps: float = 1e-8):
    """Witness operators ``W_g = log sigma_g - log sigma_bar`` and the plug-in bound of the reference states."""
    states = np.asarray(states)
    dim = states.shape[-1]
    states = (1 - eps) * states + eps * np.eye(dim) / dim
    states = (states + states.conj().transpose(0, 2, 1)) / 2
    mean = states.mean(0)
    if flip:
        mean = (mean + mean[::-1, ::-1]) / 2
    log_mean = _log_matrix(mean)
    witness = np.stack([_log_matrix(s) - log_mean for s in states])
    return (witness + witness.conj().transpose(0, 2, 1)) / 2, patch_bound(states, flip)


def symmetrization_gain(ansatz: Ansatz, params: Params, patches, key, flip: bool = True, reference_draws: int = 8192,
                        groups: int = 16, batch: int = 1024, table_max: int = 1024) -> dict:
    """Lower bound on the entropy gained by symmetrizing over the group that maps the first patch onto the others.

    Returns ``gain`` (nats, for the whole system, not per spin) with its standard error ``gain_sem``, and ``plug_in``, the
    patch bound of the reference batch itself (biased upwards by sampling noise; shown for comparison only).  The free
    energy of the symmetrized state obeys ``F_sym <= F - gain / beta``.
    """
    states = PatchStates(ansatz, patches, table_max)
    key_reference, key_values = jax.random.split(key)
    chunks = max(1, reference_draws // batch)
    reference = sum(np.asarray(states.mean_states(params, latent.sample(params.bias, params.weights, batch, k)))
                    for k in jax.random.split(key_reference, chunks)) / chunks
    witness, plug_in = group_witness(reference, flip)
    witness = jnp.asarray(witness)
    values = np.concatenate([np.asarray(states.witness_values(params, latent.sample(params.bias, params.weights, batch, k),
                                                              witness)) for k in jax.random.split(key_values, groups)])
    return dict(gain=float(values.mean()), gain_sem=float(values.std(ddof=1) / np.sqrt(len(values))), plug_in=plug_in,
                patch_size=states.r, patches=states.num, flip=bool(flip), draws=len(values))
