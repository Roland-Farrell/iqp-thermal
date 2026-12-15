"""Dense reference calculations for small systems (``n`` up to about 12).

Nothing here is used in training.  These functions build ``2^n``-dimensional objects to check the scalable code and to
evaluate a trained state against the exact Gibbs state.
"""
from __future__ import annotations

import numpy as np

from . import latent
from .ansatz import Ansatz, Params
from .hamiltonian import SpinHamiltonian, _MATRICES


def _rotation(letter: str, angle: float) -> np.ndarray:
    return np.cos(angle / 2) * _MATRICES["I"] - 1j * np.sin(angle / 2) * _MATRICES[letter]


def _layer(single_qubit_gates) -> np.ndarray:
    out = np.array([[1.0 + 0j]])
    for gate in single_qubit_gates:
        out = np.kron(out, gate)
    return out


def unitary(ansatz: Ansatz, params: Params) -> np.ndarray:
    """``U = V_out W V_in`` as a ``2^n x 2^n`` matrix (qubit 0 leftmost)."""
    n = ansatz.n
    if n > 12:
        raise ValueError("unitary() is meant for n <= 12")
    out, inp = np.asarray(params.out), np.asarray(params.inp)
    v_in = _layer(_rotation("Y", b) for b in inp)
    v_out = _layer(_rotation("Z", g) @ _rotation("Y", b) for b, g in out)
    hadamard = _layer([np.array([[1, 1], [1, -1]]) / np.sqrt(2)] * n)
    spins = 1 - 2 * latent.all_bitstrings(n)                         # eigenvalues of X_i on the X-basis states
    phase = spins @ np.asarray(params.theta_x)
    for (i, j), theta in zip(ansatz.bonds, np.asarray(params.theta_xx)):
        phase = phase + theta * spins[:, i] * spins[:, j]
    w = hadamard @ (np.exp(-1j * phase)[:, None] * hadamard)
    return v_out @ w @ v_in


def latent_probabilities(params: Params) -> np.ndarray:
    """``p(z)`` for all ``2^n`` bitstrings, in the order of :func:`iqp_thermal.latent.all_bitstrings`."""
    import jax.numpy as jnp
    z = latent.all_bitstrings(len(np.asarray(params.bias)))
    return np.exp(np.asarray(latent.log_prob(params.bias, params.weights, jnp.asarray(z))))


def density_matrix(ansatz: Ansatz, params: Params) -> np.ndarray:
    """``rho = sum_z p(z) U|z><z|U^dag``."""
    u = unitary(ansatz, params)
    return (u * latent_probabilities(params)[None, :]) @ u.conj().T


def gibbs_state(hamiltonian: SpinHamiltonian, beta: float) -> np.ndarray:
    """``exp(-beta H) / Z``."""
    energies, vectors = np.linalg.eigh(hamiltonian.dense())
    weights = np.exp(-beta * (energies - energies.min()))
    weights /= weights.sum()
    return (vectors * weights[None, :]) @ vectors.conj().T


def free_energy(hamiltonian: SpinHamiltonian, beta: float) -> float:
    """Exact ``F = -log(Z) / beta``."""
    energies = np.linalg.eigvalsh(hamiltonian.dense())
    shifted = energies - energies.min()
    return float(energies.min() - np.log(np.sum(np.exp(-beta * shifted))) / beta)


def ansatz_free_energy(hamiltonian: SpinHamiltonian, ansatz: Ansatz, params: Params, beta: float) -> dict:
    """Exact ``F = E - S / beta`` of the ansatz state from dense matrices (``S`` = Shannon entropy of ``p``)."""
    u = unitary(ansatz, params)
    p = latent_probabilities(params)
    branch = np.real(np.einsum("az,ab,bz->z", u.conj(), hamiltonian.dense(), u))
    energy = float(p @ branch)
    entropy = float(-np.sum(p[p > 0] * np.log(p[p > 0])))
    return dict(F=energy - entropy / beta, E=energy, S=entropy)


def _sqrt_psd(matrix: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh((matrix + matrix.conj().T) / 2)
    return (vectors * np.sqrt(np.clip(values, 0, None))[None, :]) @ vectors.conj().T


def fidelity(rho: np.ndarray, sigma: np.ndarray) -> float:
    """Uhlmann fidelity ``(Tr sqrt(sqrt(rho) sigma sqrt(rho)))^2`` (the squared convention)."""
    root = _sqrt_psd(rho)
    values = np.linalg.eigvalsh(root @ sigma @ root)
    return float(np.sum(np.sqrt(np.clip(values, 0, None))) ** 2)


def von_neumann_entropy(rho: np.ndarray) -> float:
    """``-Tr rho log rho`` (natural logarithm)."""
    values = np.linalg.eigvalsh((rho + rho.conj().T) / 2)
    values = values[values > 1e-15]
    return float(-np.sum(values * np.log(values)))


def relative_entropy_to_gibbs(rho: np.ndarray, hamiltonian: SpinHamiltonian, beta: float) -> float:
    """``S(rho || rho_beta) = beta (F[rho] - F_exact)`` with ``F[rho] = Tr(rho H) - S(rho) / beta``, from dense matrices."""
    energy = float(np.real(np.trace(rho @ hamiltonian.dense())))
    return beta * (energy - von_neumann_entropy(rho) / beta - free_energy(hamiltonian, beta))
