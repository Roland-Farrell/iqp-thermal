import jax
import jax.numpy as jnp
import numpy as np

from helpers import random_params, reduced_state
from iqp_thermal import Ansatz, exact, graphs, latent
from iqp_thermal.symmetrize import PatchStates, patch_bound, ring_patches, symmetrization_gain, torus_patches

N = 8
ANSATZ = Ansatz(N, graphs.ring(N))


def _exact_patch_states(params, patches):
    rho = exact.density_matrix(ANSATZ, params)
    return np.stack([reduced_state(rho, patch, N) for patch in patches])


def test_patch_states_match_partial_traces():
    params = random_params(ANSATZ, 0, latent_scale=1.0)
    patches = ring_patches(N, 3)
    reference = _exact_patch_states(params, patches)
    z = jnp.asarray(latent.all_bitstrings(N))
    p = jnp.asarray(exact.latent_probabilities(params))
    for table_max in (1024, 0):                       # table over light-cone patterns, and the per-draw path
        states = PatchStates(ANSATZ, patches, table_max=table_max)
        assert states.use_table == (table_max > 0)
        assert np.abs(np.asarray(states.mean_states(params, z, p)) - reference).max() < 1e-11


def test_gain_is_a_lower_bound_on_the_patch_quantity():
    params = random_params(ANSATZ, 1, latent_scale=1.5)
    patches = ring_patches(N, 3)
    for flip in (True, False):
        exact_bound = patch_bound(_exact_patch_states(params, patches), flip)
        assert exact_bound > 0
        result = symmetrization_gain(ANSATZ, params, patches, jax.random.PRNGKey(0), flip=flip, reference_draws=4096,
                                     groups=8, batch=512)
        assert result["gain"] <= exact_bound + 4 * result["gain_sem"]
        assert result["gain"] > 0.5 * exact_bound       # the witness of a large reference batch is close to optimal


def test_symmetric_state_gains_nothing():
    uniform = random_params(ANSATZ, 2)
    uniform = uniform._replace(theta_x=jnp.full(N, 0.3), theta_xx=jnp.full(N, -0.2), out=jnp.tile(jnp.array([0.4, 0.1]), (N, 1)),
                               inp=jnp.zeros(N), bias=jnp.zeros(N), weights=jnp.zeros((N, N)))
    states = _exact_patch_states(uniform, ring_patches(N, 3))
    assert abs(patch_bound(states, flip=False)) < 1e-10


def test_patch_helpers():
    assert ring_patches(6, 2)[5] == [5, 0]
    patches = torus_patches(3, 3, [(0, 0), (1, 0), (0, 1), (1, 1)])
    assert len(patches) == 9 and patches[0] == [0, 1, 3, 4] and patches[8] == [8, 6, 2, 0]
    try:
        PatchStates(Ansatz(4, [(0, 1)]), [[0, 1], [1, 2]])       # the second patch has an outside neighbour, the first none
    except ValueError:
        return
    raise AssertionError("patches with different surroundings were accepted")
