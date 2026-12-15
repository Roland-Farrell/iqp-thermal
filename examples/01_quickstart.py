"""Quickstart: thermal states of a small transverse-field spin glass, checked against exact diagonalization.

    H = sum_<ij> J_ij Z_i Z_j - h sum_i X_i     on a random 3-regular graph with 10 sites,  J_ij = N(0, 1) / sqrt(3)

Runs in about a minute with the light schedule.  Use Protocol.paper() for the schedule of the paper.
"""
import numpy as np

from iqp_thermal import Ansatz, SpinHamiltonian, exact, graphs
from iqp_thermal.train import Protocol, train

n, k, h = 10, 3, 0.3
bonds = graphs.random_regular(n, k, seed=0)
couplings = graphs.gaussian_couplings(bonds, seed=0, scale=1 / np.sqrt(k))
hamiltonian = SpinHamiltonian.ising(n, bonds, couplings, hx=-h)       # note the sign: -h sum_i X_i
ansatz = Ansatz.from_hamiltonian(hamiltonian)                         # one Rxx gate on every bond of the graph

results = train(hamiltonian, ansatz, betas=(0.6, 1.0, 1.4), protocol=Protocol.quick(), seed=0)

print("\n beta   F/N ansatz   F/N exact   relative entropy / N   fidelity")
for beta, point in results.items():
    rho = exact.density_matrix(ansatz, point.params)                  # dense 2^n objects: for checking only
    f_exact = exact.free_energy(hamiltonian, beta)
    fidelity = exact.fidelity(rho, exact.gibbs_state(hamiltonian, beta))
    print(f"{beta:5.2f}   {point.F / n:+.5f}     {f_exact / n:+.5f}    {beta * (point.F - f_exact) / n:.5f}"
          f"                {fidelity:.4f}")
