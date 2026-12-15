"""Any one- and two-qubit Pauli Hamiltonian, with the entangling gates on a graph of your choice.

Model: an XXZ chain in a tilted field.  The gates are placed on nearest and next-nearest neighbours, which is not the graph
of the Hamiltonian.  The free energy of the ansatz is an upper bound on the exact one for any choice.

The schedule was tuned on Ising-type models.  For another model, check the result against a reference where you can.
"""
from iqp_thermal import Ansatz, SpinHamiltonian, exact, graphs
from iqp_thermal.train import Protocol, train

n = 8
chain = graphs.chain(n)
hamiltonian = SpinHamiltonian.xyz(n, chain, jx=0.5, jy=0.5, jz=-1.0, hx=-0.4, hz=0.2)
# the same thing written term by term:
#   SpinHamiltonian(n, [(0.5, {i: "X", j: "X"}) for i, j in chain] + [(0.5, {i: "Y", j: "Y"}) for i, j in chain] + ...)

for name, bonds in (("gates on the chain", chain),
                    ("gates on first and second neighbours", chain + [(i, i + 2) for i in range(n - 2)])):
    ansatz = Ansatz(n, bonds)
    result = train(hamiltonian, ansatz, betas=(1.0,), protocol=Protocol.quick(), seed=0, verbose=False)[1.0]
    gap = (result.F - exact.free_energy(hamiltonian, 1.0)) / n
    print(f"{name:<40s} {ansatz.num_two_qubit_gates:2d} two-qubit gates   F/N above exact by {gap:.4f}")
