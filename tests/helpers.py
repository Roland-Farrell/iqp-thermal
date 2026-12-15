"""Shared helpers for the tests."""
import jax.numpy as jnp
import numpy as np

from iqp_thermal import Params, SpinHamiltonian


def random_params(ansatz, seed=0, entangle=True, gate_scale=0.8, latent_scale=0.5):
    rng = np.random.default_rng(seed)
    n = ansatz.n
    return Params(jnp.asarray(rng.uniform(-gate_scale, gate_scale, n)),
                  jnp.asarray(rng.uniform(-gate_scale, gate_scale, len(ansatz.bonds)) * float(entangle)),
                  jnp.asarray(rng.uniform(-1, 1, (n, 2))), jnp.asarray(rng.uniform(-1, 1, n)),
                  jnp.asarray(rng.uniform(-latent_scale, latent_scale, n)),
                  jnp.asarray(np.tril(rng.uniform(-latent_scale, latent_scale, (n, n)), -1)))


def random_two_local(n, bonds, seed=0):
    """All nine couplings on every bond and all three fields on every site, with random coefficients."""
    rng = np.random.default_rng(seed)
    terms = [(rng.normal(), {i: a, j: b}) for i, j in bonds for a in "XYZ" for b in "XYZ"]
    terms += [(rng.normal(), {i: a}) for i in range(n) for a in "XYZ"]
    return SpinHamiltonian(n, terms)


def branch_energies(unitary, matrix):
    """<z|U^dag M U|z> for every basis state z."""
    return np.real(np.einsum("az,ab,bz->z", unitary.conj(), matrix, unitary))


def reduced_state(rho, sites, n):
    """Partial trace of a dense state onto ``sites`` (in the given order)."""
    sites = list(sites)
    rest = [q for q in range(n) if q not in sites]
    tensor = rho.reshape([2] * (2 * n))
    tensor = tensor.transpose(sites + rest + [n + q for q in sites] + [n + q for q in rest])
    d, e = 2 ** len(sites), 2 ** len(rest)
    return np.einsum("aebe->ab", tensor.reshape(d, e, d, e))
