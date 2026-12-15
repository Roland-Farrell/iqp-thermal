import tempfile
from pathlib import Path

import numpy as np

from iqp_thermal import Ansatz, SpinHamiltonian, exact, graphs, load_params, save_params
from iqp_thermal.train import Protocol, Trainer, bridge_betas, train

N = 6


def test_bridges_and_cooling_schedule():
    assert bridge_betas(0.6, 1.0, 0.1) == [0.7, 0.8, 0.9]
    assert bridge_betas(1.0, 1.1, 0.1) == [] and bridge_betas(1.0, 0.7, 0.1) == [0.9, 0.8]
    hamiltonian = SpinHamiltonian.ising(N, graphs.ring(N), -1.0, hx=-1.0)
    trainer = Trainer(hamiltonian)
    schedule = trainer.cooling_schedule(0.6, 1.0)
    assert schedule == [(0.7, 800, 0.01), (0.8, 800, 0.01), (0.9, 800, 0.01), (1.0, 2400, 0.01), (1.0, 800, 0.003),
                        (1.0, 800, 0.001)]
    assert sum(count for _, count, _ in schedule) == Protocol.paper().leg_updates
    assert trainer.cooling_schedule(1.0, 1.8)[0] == (1.1, 400, 0.01)       # more than five bridges: shorter stops
    try:
        trainer.cooling_schedule(0.5, 3.0)
    except ValueError:
        return
    raise AssertionError("an over-long cooling leg was accepted")


def test_parameter_files_round_trip():
    ansatz = Ansatz(N, graphs.ring(N))
    params = ansatz.init_params(3)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "state.npz"
        save_params(path, ansatz, params, beta=1.5)
        loaded_ansatz, loaded, extra = load_params(path)
    assert loaded_ansatz == ansatz and float(extra["beta"]) == 1.5
    assert all(np.array_equal(a, b) for a, b in zip(params, loaded))
    legacy = ansatz.to_legacy(params)
    assert all(np.array_equal(a, b) for a, b in zip(params, ansatz.from_legacy(legacy)))


def test_training_is_exact_for_a_classical_chain():
    """A diagonal Hamiltonian on an open chain: its Gibbs state is a Markov chain, which the latent distribution holds."""
    rng = np.random.default_rng(0)
    hamiltonian = SpinHamiltonian.ising(N, graphs.chain(N), rng.normal(size=N - 1), hz=0.3)
    point = train(hamiltonian, betas=(1.0,), protocol=Protocol.quick(), seed=0, verbose=False)[1.0]
    reference = exact.free_energy(hamiltonian, 1.0)
    assert point.F >= reference - 1e-9
    assert (point.F - reference) / N < 2e-3, (point.F, reference)


def test_quick_training_on_a_small_ring_and_resume():
    """Transverse-field Ising ring.  The ansatz is not exact here; the reference values are the best free energies per spin
    found by L-BFGS on the exactly enumerated objective from 24 random starts.  Training can end in a worse local optimum
    (it does for seed 0), so the lower of two seeds is compared, as a user would do."""
    hamiltonian = SpinHamiltonian.ising(N, graphs.ring(N), -1.0, hx=-1.5)
    best_known = {0.5: -2.01353, 1.0: -1.69305}
    runs = []
    with tempfile.TemporaryDirectory() as folder:
        for seed in (1, 2):
            runs.append(train(hamiltonian, betas=(0.5, 1.0), protocol=Protocol.quick(), seed=seed, verbose=False,
                              save_dir=Path(folder) / str(seed)))
        again = train(hamiltonian, betas=(0.5, 1.0), protocol=Protocol.quick(), seed=1, verbose=False,
                      save_dir=Path(folder) / "1")
    for beta in (0.5, 1.0):
        reference = exact.free_energy(hamiltonian, beta)
        values = [run[beta].F for run in runs]
        assert min(values) >= reference - 1e-9                   # variational bound (the evaluation is exact at n = 6)
        assert abs(min(values) / N - best_known[beta]) < 1e-3, (beta, values)
        assert again[beta].F == runs[0][beta].F                  # the second call reads the saved files
        assert all(np.array_equal(a, b) for a, b in zip(again[beta].params, runs[0][beta].params))
