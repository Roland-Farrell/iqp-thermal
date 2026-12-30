# Figures of the paper

Scripts and data that reproduce figures of

> M. Funck, C. S. Rieger, R. Puig, R. Chang, Q. C. Nguyen, S. Ramos-Calderer, S. Thanasilp and R. C. Farrell,
> *Classically trained IQP ensembles for Gibbs state preparation on a quantum computer*,
> [arXiv:2612.40139](https://arxiv.org/abs/2612.40139).

Each script reads only the tables in `data/` and writes a PDF and a PNG into `figures/`.
The output is identical, pixel for pixel, to the figure in the paper.

## Running

```
pip install matplotlib pandas        # or: pip install -e ".[paper]" from the repository root
python paper/benchmark.py
```

The text is set with LaTeX, so a TeX installation is needed. The scripts do not import `iqp_thermal`.

## Scripts

Figure numbers are those of arXiv:2612.40139v1.

| Script | Figure | Shows |
|---|---|---|
| `benchmark.py` | 2 | fidelity and relative entropy of the trained ansatz against the exact Gibbs state and PT-QMC |
| `negativity.py` | 3 | one-spin log-negativity of the ansatz over the (h, 1/β) plane, and the cut at h = 0.3 |
| `helios_transition.py` | 4 | spin-glass susceptibility, its size exponent, and correlators measured on Helios-1 |
| `bitstrings.py` | 5 | measured N = 96 bitstrings: snapshots, overlap distribution, principal components |
| `star_geometry.py` | 6 | the star geometry used for the negativity (a schematic, no data) |
| `ising.py` | 7 | fidelity and entropy gain for the 1D and 2D Ising models, with and without symmetrization |
| `bitstrings.py --source ptqmc` | 8 | the analysis of Fig. 5 on PT-QMC samples of the exact Gibbs state |

Not included: Fig. 1 is a drawing, and Figs. 9 to 11 (principal components, maximum mean discrepancy and cluster counts) were
made with separate analysis code. The trained circuit parameters are not included either; the tables hold the plotted values.

## Data

All energies are in units where the couplings are `J_ij ~ N(0, 1)/sqrt(k)` (Figs. 2, 4, 5, 8) or `J_ij = ±1/sqrt(k)` (Fig. 3).
The Hamiltonian is `sum J_ij Z_i Z_j - h sum X_i` on a random `k`-regular graph. Log-negativities are in bits, entropies in nats.

### `data/benchmark/`

| File | Rows | Columns |
|---|---|---|
| `fidelity_vs_beta.csv` | 4 fields × 8 temperatures, N = 12, k = 6 | `F2`, `F2_sem`: fidelity with the exact Gibbs state, mean and standard error over `instances` |
| `fidelity_vs_size.csv` | N = 8 to 20 at k = 6, h = 0.3, β = 3 | as above |
| `relative_entropy.csv` | N = 8 to 96 for k = 3, 6 and N−1, at h = 0.3, β = 3 | `relative_entropy_per_spin` between ansatz and Gibbs state, and its standard error |

### `data/negativity/`

Bimodal couplings, k = 3, N = 96, six disorder instances, 576 spins in total.

| File | Rows | Columns |
|---|---|---|
| `map.csv` | 9 fields × 36 temperatures | `logneg_bits`: mean over spins and instances; `cuts_with_negativity_of_576`; `detected`: 1 if any spin has a negative partial-transpose eigenvalue |
| `cut_h0.3.csv` | 42 temperatures at h = 0.3 | `logneg_mixed_bits` for the mixed state, `logneg_pure_bits` for the pure states of the ensemble |
| `staircase.csv` | one per field | coldest temperature without and hottest temperature with a detection (as β), and the boundary drawn between them |
| `phase_boundary.csv` | one per field | PT-QMC estimate `T_x` of the transition from the N = 48 and 96 susceptibilities, with the 16th and 84th percentiles of the bootstrap over disorder instances; empty where there is no crossing |

`detected` is 1 with `logneg_bits` equal to 0 in a single cell (h = 0.025, β = 1.6): the map run found no negativity there, and two
further sample sets each found it on one spin.

### `data/helios/`

Measurements on Quantinuum's Helios-1, k = 6, h = 0.3, β = 0.6, 1.0, 1.4, 1.8, 2.2, 3.0.

| File | Rows | Columns |
|---|---|---|
| `chi_sg_points.csv` | 150: six instances each for N = 8, 16, 32, 48 and one for N = 96, six temperatures | `chi_helios` with its shot-noise error, `chi_noiseless` for the ansatz, `chi_reference` for the Gibbs state (exact at N = 8, PT-QMC above) |
| `n96_zz_connected.csv` | 4,560 pairs of the N = 96 instance | connected `<Z_i Z_j>` at β = 1.0 and 3.0, noiseless and from 400 shots, and the graph distance of the pair |
| `n96_x.csv` | 96 qubits | `<X_i>` at β = 1.0 and 3.0, noiseless and from 200 shots; at β = 3.0 the measured longitudinal field and the single-spin estimate |
| `n96_rms_by_distance.csv` | 5 temperatures × 4 distances | rms connected correlation over all pairs at each graph distance, noiseless and measured |
| `n96_bitstrings.npz` | arrays `spins_beta0.6`, `spins_beta1.4`, `spins_beta3.0` | 400 measured z-basis bitstrings each, shape (400, 96), entries ±1 |

### `data/ptqmc/`

`n96_samples.npz` has the same layout as `n96_bitstrings.npz`, with 400 z-basis samples of the exact Gibbs state per temperature.
Each is one imaginary-time slice of a path-integral Monte Carlo configuration with parallel tempering, taken 120 sweeps apart from
four independent replicas.

### `data/ising/`

One file per geometry and transverse field, N = 12, `H = -sum Z_i Z_j - h sum X_i`. Columns: `fidelity` of the trained state with the
exact Gibbs state (Uhlmann fidelity, squared) and `fidelity_symmetrized` after averaging over lattice translations and the global
spin flip; `entropy_gain` from that average and its lower bound from a patch of eight spins.
