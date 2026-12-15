"""A clean transverse-field Ising ring, and the entropy gained by symmetrizing the trained state.

    H = -sum_i Z_i Z_{i+1} - h sum_i X_i        (8 sites, h = 0.7: ferromagnetic side)

The trained state breaks the symmetries of the Hamiltonian (it picks one magnetization sector and is not translation
invariant).  Averaging over the symmetry group, by applying a random translation and a random global flip to each shot,
keeps the energy and raises the entropy, so the free energy of the symmetrized state is lower by at least gain / beta.
The gain is bounded from below with patches of a few spins (iqp_thermal.symmetrize).
"""
import jax

from iqp_thermal import Ansatz, SpinHamiltonian, exact, graphs
from iqp_thermal.symmetrize import ring_patches, symmetrization_gain
from iqp_thermal.train import Protocol, train

n, h, beta = 8, 0.7, 1.0
hamiltonian = SpinHamiltonian.ising(n, graphs.ring(n), -1.0, hx=-h)
ansatz = Ansatz.from_hamiltonian(hamiltonian)
point = train(hamiltonian, ansatz, betas=(beta,), protocol=Protocol.quick(), verbose=False)[beta]

f_exact = exact.free_energy(hamiltonian, beta)
print(f"trained state                  F/N  = {point.F / n:+.5f}    (exact {f_exact / n:+.5f})")
for r in (2, 4, 6):
    result = symmetrization_gain(ansatz, point.params, ring_patches(n, r), jax.random.PRNGKey(0), flip=True)
    bound = point.F - result["gain"] / beta
    print(f"symmetrized, {r}-spin patches:   F/N <= {bound / n:+.5f}    (entropy gain >= {result['gain']:.4f} "
          f"+- {result['gain_sem']:.4f} nats)")
