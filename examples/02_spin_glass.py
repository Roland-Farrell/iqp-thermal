"""A transverse-field spin glass on a random regular graph, with the spin-glass susceptibility of the trained states.

    H = sum_<ij> J_ij Z_i Z_j - h sum_i X_i,     J_ij = N(0, 1) / sqrt(k) on a random k-regular graph

Nothing here scales exponentially with n: the same script runs at n = 96 (with Protocol.paper(), for hours).
"""
import jax
import numpy as np

from iqp_thermal import Ansatz, SpinHamiltonian, graphs
from iqp_thermal.observables import ZCorrelations
from iqp_thermal.train import Protocol, train

n, k, h, seed = 16, 3, 0.3, 0
bonds = graphs.random_regular(n, k, seed)
couplings = graphs.gaussian_couplings(bonds, seed, scale=1 / np.sqrt(k))
hamiltonian = SpinHamiltonian.ising(n, bonds, couplings, hx=-h)
ansatz = Ansatz.from_hamiltonian(hamiltonian)
print(f"{n} qubits, {ansatz.num_two_qubit_gates} two-qubit gates")

results = train(hamiltonian, ansatz, betas=(0.6, 1.0, 1.4), protocol=Protocol.quick(), seed=0, save_dir="runs/spin_glass")

correlations = ZCorrelations(ansatz)
print("\n beta   F/N        S/N      chi_SG")
for beta, point in results.items():
    chi = correlations.susceptibility(point.params, jax.random.PRNGKey(1))
    print(f"{beta:5.2f}   {point.F / n:+.5f}   {point.S / n:.4f}   {chi['chi']:.3f} +- {chi['chi_sem']:.3f}")
