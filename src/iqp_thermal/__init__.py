"""Variational thermal states with an IQP circuit, single-qubit rotations and a classical latent distribution."""
import jax

jax.config.update("jax_enable_x64", True)

from .hamiltonian import SpinHamiltonian  # noqa: E402
from .ansatz import Ansatz, Params, save_params, load_params  # noqa: E402
from .energy import EnergyModel  # noqa: E402

__all__ = ["SpinHamiltonian", "Ansatz", "Params", "EnergyModel", "save_params", "load_params"]
__version__ = "0.1.0"
