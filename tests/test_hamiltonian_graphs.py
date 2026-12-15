import numpy as np

from iqp_thermal import Ansatz, SpinHamiltonian, graphs
from iqp_thermal.hamiltonian import pauli_matrix


def test_three_qubit_terms_are_rejected():
    try:
        SpinHamiltonian(4, [(1.0, {0: "Z", 1: "Z", 2: "Z"})])
    except ValueError as error:
        assert "one- and two-qubit" in str(error)
    else:
        raise AssertionError("a three-qubit term was accepted")


def test_bad_terms_are_rejected():
    for bad in ([(1.0, {0: "Z", 4: "Z"})], [(1.0, {0: "A"})], [(1.0, "ZZ")], []):
        try:
            SpinHamiltonian(4, bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


def test_input_forms_agree_and_dense_is_hermitian():
    a = SpinHamiltonian(3, [(0.7, {0: "X", 2: "Y"}), (-0.2, {1: "Z"})])
    b = SpinHamiltonian(3, [(0.7, "XIY"), (-0.2, [(1, "Z")])])
    assert np.allclose(a.dense(), b.dense())
    assert np.allclose(a.dense(), a.dense().conj().T)
    assert np.allclose(a.dense(), 0.7 * pauli_matrix(3, {0: "X", 2: "Y"}) - 0.2 * pauli_matrix(3, {1: "Z"}))


def test_ising_constructor_and_bonds():
    bonds = graphs.ring(5)
    h = SpinHamiltonian.ising(5, bonds, -1.0, hx=-0.5)
    assert len(h) == 10 and set(h.bonds) == set(bonds)
    assert Ansatz.from_hamiltonian(h).bonds == h.bonds
    ground = np.linalg.eigvalsh(h.dense())[0]
    mirrored = np.linalg.eigvalsh(SpinHamiltonian.ising(5, bonds, -1.0, hx=+0.5).dense())[0]
    assert abs(ground - mirrored) < 1e-10          # the sign of the transverse field does not change the spectrum


def test_graphs():
    assert len(graphs.ring(8)) == 8 and len(graphs.chain(8)) == 7 and len(graphs.complete(6)) == 15
    assert len(graphs.square_lattice(4, 3)) == 24 and len(graphs.square_lattice(4, 3, periodic=False)) == 17
    for n, k, seed in ((12, 3, 0), (16, 6, 1), (10, 9, 2), (48, 3, 3)):
        bonds = graphs.random_regular(n, k, seed)
        degree = np.bincount(np.asarray(bonds).ravel(), minlength=n)
        assert np.all(degree == k) and len(set(bonds)) == len(bonds) == n * k // 2
        assert all(i < j for i, j in bonds)
    assert graphs.random_regular(12, 3, 5) == graphs.random_regular(12, 3, 5)
    assert set(np.unique(graphs.bimodal_couplings(bonds, 0, 0.5))) <= {-0.5, 0.5}
