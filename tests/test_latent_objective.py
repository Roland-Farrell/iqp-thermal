import jax
import jax.numpy as jnp
import numpy as np

from helpers import random_params, random_two_local
from iqp_thermal import Ansatz, EnergyModel, SpinHamiltonian, exact, graphs, latent
from iqp_thermal.objective import evaluate, exact_free_energy, make_loss

N = 5
BONDS = graphs.ring(N)


def test_latent_distribution_is_normalized_and_sampled_correctly():
    params = random_params(Ansatz(N, BONDS), 1, latent_scale=1.5)
    z = latent.all_bitstrings(N)
    p = np.exp(np.asarray(latent.log_prob(params.bias, params.weights, jnp.asarray(z))))
    assert abs(p.sum() - 1) < 1e-12
    draws = np.asarray(latent.sample(params.bias, params.weights, 200000, jax.random.PRNGKey(0)))
    assert set(np.unique(draws)) <= {0, 1}
    frequency = np.bincount(draws @ (2 ** np.arange(N)[::-1]), minlength=2 ** N) / len(draws)
    assert np.abs(frequency - p).max() < 5 * np.sqrt(p.max() / len(draws))


def test_upper_triangle_of_weights_is_ignored():
    params = random_params(Ansatz(N, BONDS), 2)
    z = jnp.asarray(latent.all_bitstrings(N))
    noisy = params.weights + jnp.triu(jnp.ones((N, N)))
    assert np.allclose(latent.log_prob(params.bias, params.weights, z), latent.log_prob(params.bias, noisy, z))


def test_free_energy_matches_dense_and_bounds_the_exact_one():
    hamiltonian = random_two_local(N, BONDS, 3)
    ansatz = Ansatz.from_hamiltonian(hamiltonian)
    model = EnergyModel(hamiltonian, ansatz)
    for seed in range(3):
        params = random_params(ansatz, seed)
        for beta in (0.3, 2.0):
            ours = exact_free_energy(model, params, beta)
            dense = exact.ansatz_free_energy(hamiltonian, ansatz, params, beta)
            assert abs(ours["F"] - dense["F"]) < 1e-11 and abs(ours["S"] - dense["S"]) < 1e-11
            assert ours["F"] >= exact.free_energy(hamiltonian, beta) - 1e-10
            rho = exact.density_matrix(ansatz, params)
            gap = exact.relative_entropy_to_gibbs(rho, hamiltonian, beta)      # entropy from the eigenvalues of rho
            assert abs(gap - beta * (ours["F"] - exact.free_energy(hamiltonian, beta))) < 1e-8


def test_sampled_evaluation_agrees_with_enumeration():
    hamiltonian = random_two_local(N, BONDS, 4)
    model = EnergyModel(hamiltonian)
    params = random_params(model.ansatz, 4)
    reference = exact_free_energy(model, params, 1.2)
    sampled = evaluate(model, params, 1.2, jax.random.PRNGKey(1), groups=32, batch=512)
    assert abs(sampled["F"] - reference["F"]) < 5 * sampled["F_sem"]
    assert evaluate(model, params, 1.2, jax.random.PRNGKey(1), exact_up_to=N)["F_sem"] == 0.0


def test_gradient_estimator_is_unbiased():
    hamiltonian = SpinHamiltonian.xyz(N, BONDS, jx=0.3, jy=-0.4, jz=1.0, hx=-0.7, hz=0.2)
    model = EnergyModel(hamiltonian)
    params = random_params(model.ansatz, 6)
    beta = 1.3

    def exact_f(p):
        z = jnp.asarray(latent.all_bitstrings(N))
        logp = latent.log_prob(p.bias, p.weights, z)
        return jnp.sum(jnp.exp(logp) * (model.per_string(p, z) + logp / beta))

    target = jax.grad(exact_f)(params)
    grad = jax.jit(jax.grad(lambda p, z: make_loss(model)(p, z, beta)[0]))
    samples = []
    for key in jax.random.split(jax.random.PRNGKey(2), 300):
        z = latent.sample(params.bias, params.weights, 256, key)
        samples.append(np.concatenate([np.asarray(g).ravel() for g in grad(params, z)]))
    samples = np.asarray(samples)
    truth = np.concatenate([np.asarray(g).ravel() for g in target])
    sem = samples.std(0, ddof=1) / np.sqrt(len(samples))
    active = sem > 1e-12                                  # the unused upper triangle of the weights has zero gradient
    zscore = (samples.mean(0)[active] - truth[active]) / sem[active]
    assert np.abs(truth[~active]).max() < 1e-12
    assert np.abs(zscore).max() < 4.5 and abs(np.sqrt(np.mean(zscore ** 2)) - 1) < 0.35
