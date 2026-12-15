import jax
import jax.numpy as jnp
import numpy as np

from helpers import random_params
from iqp_thermal import Ansatz, exact, graphs, latent
from iqp_thermal.export import gate_list, sample_inputs, to_qasm
from iqp_thermal.hamiltonian import _MATRICES, pauli_matrix
from iqp_thermal.observables import TermAverager, ZCorrelations, expectation_values

N = 5
ANSATZ = Ansatz(N, graphs.ring(N) + [(0, 2)])


def _simulate(n, gates):
    """Dense matrix of a gate list (qubit 0 leftmost)."""
    def embed(ops):
        out = np.array([[1.0 + 0j]])
        for q in range(n):
            out = np.kron(out, ops.get(q, _MATRICES["I"]))
        return out
    rot = lambda letter, angle: np.cos(angle / 2) * _MATRICES["I"] - 1j * np.sin(angle / 2) * _MATRICES[letter]
    total = np.eye(2 ** n, dtype=complex)
    for name, qubits, angle in gates:
        if name == "x":
            gate = embed({qubits[0]: _MATRICES["X"]})
        elif name == "rxx":
            xx = embed({qubits[0]: _MATRICES["X"], qubits[1]: _MATRICES["X"]})
            gate = np.cos(angle / 2) * np.eye(2 ** n) - 1j * np.sin(angle / 2) * xx
        else:
            gate = embed({qubits[0]: rot(name[1].upper(), angle)})
        total = gate @ total
    return total


def test_gate_list_reproduces_the_unitary():
    params = random_params(ANSATZ, 0)
    assert np.abs(_simulate(N, gate_list(ANSATZ, params)) - exact.unitary(ANSATZ, params)).max() < 1e-12
    z = np.array([1, 0, 1, 1, 0])
    column = _simulate(N, gate_list(ANSATZ, params, z))[:, 0]
    index = int(z @ (2 ** np.arange(N)[::-1]))
    assert np.abs(column - exact.unitary(ANSATZ, params)[:, index]).max() < 1e-12


def test_qasm_text():
    params = random_params(ANSATZ, 1)
    text = to_qasm(ANSATZ, params, z=[0, 1, 0, 0, 1])
    assert text.startswith("OPENQASM 2.0;") and text.count("iqp_rxx(") == len(ANSATZ.bonds) + 1
    assert text.count("\nx q[") == 2 and "measure q -> c;" in text
    assert sample_inputs(params, 7, jax.random.PRNGKey(0)).shape == (7, N)


def test_expectation_values_and_susceptibility():
    params = random_params(ANSATZ, 2, latent_scale=1.0)
    rho = exact.density_matrix(ANSATZ, params)
    operators = [{0: "X"}, {1: "Y"}, {2: "Z", 4: "Z"}, {0: "X", 3: "Y"}]
    truth = np.array([np.real(np.trace(rho @ pauli_matrix(N, op))) for op in operators])
    # exact latent average through the kernel
    averager = TermAverager(ANSATZ, operators, sub_batch=8)
    z = jnp.asarray(latent.all_bitstrings(N))
    p = exact.latent_probabilities(params)
    assert np.abs(p @ np.asarray(averager.model.per_term(params, z)) - truth).max() < 1e-11
    mean, sem = expectation_values(ANSATZ, params, operators, jax.random.PRNGKey(0), groups=32, batch=256)
    assert np.abs((mean - truth) / sem).max() < 4.5
    # connected spin-glass susceptibility
    m = np.array([np.real(np.trace(rho @ pauli_matrix(N, {i: "Z"}))) for i in range(N)])
    c = np.array([[np.real(np.trace(rho @ pauli_matrix(N, {i: "Z"}) @ pauli_matrix(N, {j: "Z"}))) for j in range(N)]
                  for i in range(N)])
    chi = np.sum((c - np.outer(m, m)) ** 2) / N
    result = ZCorrelations(ANSATZ, sub_batch=8).susceptibility(params, jax.random.PRNGKey(1), batch=256, repeats=24)
    assert abs(result["chi"] - chi) < 4.5 * result["chi_sem"]
    assert np.abs(result["correlation"] - c).max() < 0.05 and np.abs(result["magnetization"] - m).max() < 0.05
