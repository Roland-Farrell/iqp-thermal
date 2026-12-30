# iqp-thermal

Variational thermal (Gibbs) states of spin Hamiltonians with a shallow quantum circuit and a classical latent distribution.
The training is entirely classical and needs no `2^n` object: the energy of the ansatz has a closed form.

This is the code of the paper *Classically trained IQP ensembles for Gibbs state preparation on a quantum computer*,
[arXiv:2612.40139](https://arxiv.org/abs/2612.40139). The scripts and data behind its figures are in [`paper/`](paper/README.md).

## The ansatz

```
rho = sum_z p(z) U|z><z|U^dag,        U = V_out W V_in
```

- `p(z)` is a classical autoregressive distribution over bitstrings (a fully visible sigmoid belief network).
- `V_in` and `V_out` are single-qubit rotations.
- `W` is one layer of commuting gates: `Rx` on every qubit and `Rxx` on a set of pairs that you choose (an IQP circuit).

One shot on hardware is: draw `z` classically, prepare `|z>`, apply `U`.
The states `U|z>` are orthonormal, so the entropy of `rho` is the Shannon entropy of `p`, and the variational free energy

```
F = <H> - S / beta
```

can be estimated from samples of `p` alone. `F` is an upper bound on the exact free energy for any parameters, and
`beta (F - F_exact)` is the relative entropy between `rho` and the Gibbs state.

## Install

```bash
pip install -e .
```

Dependencies: `jax`, `optax`, `numpy`. Tested with Python 3.12, jax 0.10.1, optax 0.2.8 and numpy 2.4.6.
Everything runs in double precision on a CPU.

## Quickstart

```python
import numpy as np
from iqp_thermal import Ansatz, SpinHamiltonian, graphs
from iqp_thermal.train import Protocol, train

n, k, h = 10, 3, 0.3
bonds = graphs.random_regular(n, k, seed=0)
couplings = graphs.gaussian_couplings(bonds, seed=0, scale=1 / np.sqrt(k))
hamiltonian = SpinHamiltonian.ising(n, bonds, couplings, hx=-h)   # sum J_ij Z_i Z_j - h sum X_i
ansatz = Ansatz.from_hamiltonian(hamiltonian)                     # one Rxx gate per bond

results = train(hamiltonian, ansatz, betas=(0.6, 1.0, 1.4), protocol=Protocol.quick())
point = results[1.0]
print(point.F / n, point.E / n, point.S / n)                      # free energy, energy, entropy per spin
```

`examples/` has five runnable scripts:

| Script | Shows |
|---|---|
| `01_quickstart.py` | a small spin glass, checked against exact diagonalization |
| `02_spin_glass.py` | a larger spin glass and its spin-glass susceptibility |
| `03_custom_hamiltonian_and_gates.py` | an XXZ chain with gates on a graph that is not the Hamiltonian's |
| `04_export_circuit.py` | saving parameters, sampling inputs, gate list and OpenQASM |
| `05_ising_ring_and_symmetrization.py` | a clean Ising ring and the entropy gained by symmetrizing |

## What is supported

| | Supported | Not supported |
|---|---|---|
| Hamiltonian | any real sum of one- and two-qubit Pauli terms (`XX`, `YY`, `ZZ`, `XZ`, ..., fields along `X`, `Y`, `Z`), on any graph, with site-dependent coefficients | terms on three or more qubits (a `ValueError`) |
| Entangling layer | `Rxx` on any set of pairs, independent of the Hamiltonian's graph | gates on three or more qubits; more than one entangling layer |
| Single-qubit layers | a general rotation per qubit before and after the entangling layer | |
| Latent distribution | fully visible sigmoid belief network in the order of the site indices | |

The cost of one Hamiltonian term is proportional to the degree of the gate graph, so the energy of a sparse model costs
`O(n)` per bitstring and all-to-all gates cost `O(n)` per term.

Two things to keep in mind:

- **The closed-form energy is exact for every model in the table**, and the tests check it against dense matrices.
  The training schedule, however, was developed on Ising-type models (`ZZ` couplings in a transverse field).
  For another model, compare with a reference where one is available.
- **The package is flexible, the ansatz is not universal.** How close the trained state gets to the Gibbs state depends on
  the model. The free energy tells you: it is a certified upper bound, and lower is better.

If you need terms on more qubits, the place to extend is `iqp_thermal/energy.py`.

## Training

Every update draws a batch of bitstrings from `p`, evaluates their closed-form energies and takes one Adam step.
`train` runs this protocol for increasing inverse temperatures `beta_1 < beta_2 < ...`:

1. **Separable stage.** With the two-qubit gate angles frozen at zero, cool from high temperature to the target.
2. **Entangled candidate.** From the separable state, train all parameters; keep the better of the two.
3. **Cooling.** Cool the state of the previous target to the current one through intermediate temperatures 0.1 apart.
4. **Selection.** Compare the cooled state with the candidate of step 2; if the cooled state lost, train once more from
   the winner.
5. **Polish.** Add low-rate blocks until the free energy stops improving.
6. **Confirmation.** Evaluate the final parameters with fresh draws.

Every choice between candidates uses the free energy only, estimated from draws that were not used for training.

| Preset | Use | Budget |
|---|---|---|
| `Protocol.paper()` | the schedule of the paper | 1024 draws per update, 6400 updates per training leg |
| `Protocol.quick()` | tests, first experiments | 256 draws per update, 1600 updates per leg |

`Protocol` is a dataclass, so any number can be changed: `dataclasses.replace(Protocol.paper(), batch=2048)`.
`train(..., save_dir="runs/x")` writes one file per temperature and reuses them when the call is repeated.
Neighbouring targets can be at most 1.2 apart: beyond that a cooling leg has too few updates left at its target and
`train` raises an error.

**Local optima.** The optimization can end in a worse local optimum for some seeds.
Because `F` is an upper bound, it is always valid to run a few seeds (`train(..., seed=s)`) and keep the lowest `F`.
The separable warm start is the better starting point for the disordered models it was developed on.
On clean lattice models it is not always: there, also try training all parameters from the random start,
`Trainer(...).leg(ansatz.init_params(seed), schedule, beta, "cold", keep_initial=False)`, and compare the free energies.

`iqp_thermal.train.Trainer` exposes the building blocks (`updates`, `leg`, `select`) for a different schedule.

## After training

```python
import jax
from iqp_thermal import exact, save_params
from iqp_thermal.observables import ZCorrelations, expectation_values
from iqp_thermal.export import gate_list, sample_inputs, to_qasm

# expectation values of one- and two-qubit Paulis, from the same closed form (no circuit sampling)
mean, sem = expectation_values(ansatz, point.params, [{0: "X"}, {0: "Z", 3: "Z"}], jax.random.PRNGKey(0))

# all <Z_i>, <Z_i Z_j> and the connected spin-glass susceptibility, with an unbiased estimator
chi = ZCorrelations(ansatz).susceptibility(point.params, jax.random.PRNGKey(1))

# circuits: one classical input bitstring per shot, then the same gates
inputs = sample_inputs(point.params, shots=100, key=jax.random.PRNGKey(2))
qasm = to_qasm(ansatz, point.params, z=inputs[0])
save_params("state.npz", ansatz, point.params, beta=1.0)

# small systems only: dense reference objects
rho = exact.density_matrix(ansatz, point.params)
fidelity = exact.fidelity(rho, exact.gibbs_state(hamiltonian, 1.0))
```

`iqp_thermal.symmetrize` is a separate, optional module. If the Hamiltonian has lattice symmetries that the trained state
breaks, the state averaged over the symmetry group has the same energy and more entropy.
`symmetrization_gain` returns a lower bound on that entropy gain from reduced states on patches of a few spins.
It is not used in training.

## Conventions

- Qubit 0 is the leftmost factor of every tensor product, and the first bit of every bitstring.
- Rotations are `R_P(phi) = exp(-i phi P / 2)` and `Rxx(phi) = exp(-i phi X X / 2)`.
  The parameters `theta_x` and `theta_xx` are half of those angles: `W = exp(-i [sum theta_x X + sum theta_xx X X])`.
- `SpinHamiltonian.ising(n, bonds, J, hx, hz)` is `sum J Z Z + hx sum X + hz sum Z`: a field written as `-h sum X` is
  `hx = -h`. The sign of a transverse field does not change the spectrum.
- `F`, `E` and `S` returned by `train` are totals, not per spin. Entropies are in nats.
- `Ansatz.from_legacy` / `to_legacy` convert to the five-array parameter layout of the research code that produced the
  paper's data.

## Modules

| Module | Contents |
|---|---|
| `hamiltonian` | `SpinHamiltonian`: one- and two-qubit Pauli terms |
| `graphs` | chains, rings, square lattices, random regular graphs, Gaussian and bimodal couplings |
| `ansatz` | `Ansatz` (layout), `Params`, saving and loading |
| `latent` | sampling and log-probability of the latent distribution |
| `energy` | `EnergyModel`: closed-form energy per bitstring and per term |
| `objective` | free energy, its gradient estimator, evaluation |
| `train` | `Protocol`, `Trainer`, `train` |
| `observables` | Pauli expectation values, `Z` correlations, spin-glass susceptibility |
| `export` | gate list, OpenQASM, input bitstrings |
| `exact` | dense reference calculations for small systems |
| `symmetrize` | optional: entropy gain from symmetrizing a trained state |

## Tests

```bash
pip install pytest && pytest
```

or, without pytest, `python tests/run_tests.py`. The tests take a few minutes, most of it compilation.
They check the energy against dense matrices for general two-qubit Hamiltonians and several gate graphs, the gradient
estimator against the exact gradient, the variational bound, the exported circuit against the dense unitary, the
observables and patch states against dense density matrices, and a short training run against exact diagonalization.

## Licence

MIT, see `LICENSE`.

## Citation

If you use this code, please cite

```bibtex
@article{Funck:2026iqp,
  title         = {Classically trained IQP ensembles for Gibbs state preparation on a quantum computer},
  author        = {Funck, Marlene and Rieger, Carla Sophie and Puig, Ricard and Chang, Rebecca and Nguyen, Quoc Chuong
                   and Ramos-Calderer, Sergi and Thanasilp, Supanut and Farrell, Roland C.},
  year          = {2026},
  eprint        = {2612.40139},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph}
}
```
