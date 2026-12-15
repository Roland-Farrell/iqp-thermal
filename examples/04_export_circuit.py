"""From trained parameters to circuits: one latent bitstring per shot, then the same unitary for every shot."""
import jax

from iqp_thermal import Ansatz, SpinHamiltonian, graphs, load_params, save_params
from iqp_thermal.export import gate_list, sample_inputs, to_qasm
from iqp_thermal.train import Protocol, train

n = 6
hamiltonian = SpinHamiltonian.ising(n, graphs.ring(n), -1.0, hx=-1.5)
ansatz = Ansatz.from_hamiltonian(hamiltonian)
point = train(hamiltonian, ansatz, betas=(1.0,), protocol=Protocol.quick(), verbose=False)[1.0]

save_params("state_beta1.npz", ansatz, point.params, beta=1.0)       # layout + parameters in one file
ansatz, params, extra = load_params("state_beta1.npz")

inputs = sample_inputs(params, shots=3, key=jax.random.PRNGKey(0))   # the classical randomness of the mixed state
print("input bitstrings for three shots:\n", inputs)
print("\ngates for the first shot (name, qubits, angle):")
for gate in gate_list(ansatz, params, z=inputs[0]):
    print("  ", gate)
print("\nOpenQASM 2.0:\n")
print(to_qasm(ansatz, params, z=inputs[0]))
