import jax.numpy as jnp
import numpy as np

from helpers import branch_energies, random_params, random_two_local
from iqp_thermal import Ansatz, EnergyModel, SpinHamiltonian, exact, graphs, latent
from iqp_thermal.hamiltonian import pauli_matrix

N = 6
H_BONDS = graphs.ring(N) + [(0, 3), (1, 4)]
GATE_GRAPHS = {
    "bonds of the Hamiltonian": H_BONDS,
    "a different graph": [(0, 2), (2, 4), (1, 5), (3, 5), (0, 5)],
    "all pairs": graphs.complete(N),
    "no two-qubit gates": [],
}


def test_energy_matches_dense_matrices_for_general_two_local_hamiltonians():
    z = latent.all_bitstrings(N)
    for seed, (name, gate_bonds) in enumerate(GATE_GRAPHS.items()):
        hamiltonian = random_two_local(N, H_BONDS, seed)
        ansatz = Ansatz(N, gate_bonds)
        model = EnergyModel(hamiltonian, ansatz)
        params = random_params(ansatz, seed)
        reference = branch_energies(exact.unitary(ansatz, params), hamiltonian.dense())
        assert np.abs(np.asarray(model.per_string(params, jnp.asarray(z))) - reference).max() < 1e-11, name


def test_per_term_values():
    hamiltonian = random_two_local(N, H_BONDS, 5)
    ansatz = Ansatz(N, GATE_GRAPHS["a different graph"])
    model = EnergyModel(hamiltonian, ansatz)
    params = random_params(ansatz, 5)
    z = jnp.asarray(latent.all_bitstrings(N))
    per_term = np.asarray(model.per_term(params, z))
    assert per_term.shape == (2 ** N, len(hamiltonian))
    assert np.abs(per_term.sum(1) - np.asarray(model.per_string(params, z))).max() < 1e-11
    u = exact.unitary(ansatz, params)
    for k in (0, 17, 40, len(hamiltonian) - 1):
        term = hamiltonian.terms[k]
        matrix = term.coefficient * pauli_matrix(N, dict(zip(term.sites, term.paulis)))
        assert np.abs(per_term[:, k] - branch_energies(u, matrix)).max() < 1e-11


def test_separable_energy():
    hamiltonian = random_two_local(N, H_BONDS, 7)
    ansatz = Ansatz.from_hamiltonian(hamiltonian)
    model = EnergyModel(hamiltonian, ansatz)
    params = random_params(ansatz, 7, entangle=False)
    z = jnp.asarray(latent.all_bitstrings(N))
    reference = branch_energies(exact.unitary(ansatz, params), hamiltonian.dense())
    assert np.abs(np.asarray(model.per_string_separable(params, z)) - reference).max() < 1e-11
    assert np.abs(np.asarray(model.per_string(params, z)) - reference).max() < 1e-11


def test_default_layout_and_size_check():
    hamiltonian = SpinHamiltonian.ising(N, graphs.ring(N), 1.0, hx=-1.0)
    assert EnergyModel(hamiltonian).ansatz.bonds == hamiltonian.bonds
    try:
        EnergyModel(hamiltonian, Ansatz(N + 1))
    except ValueError:
        return
    raise AssertionError("size mismatch was accepted")
