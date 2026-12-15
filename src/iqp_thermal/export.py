"""Turn trained parameters into a circuit.

One shot of the state preparation is: draw a bitstring ``z`` from the latent distribution, prepare ``|z>`` and apply
``U = V_out W V_in``.  Gate conventions: ``R_P(phi) = exp(-i phi P / 2)`` and ``Rxx(phi) = exp(-i phi X X / 2)``.
"""
from __future__ import annotations

import numpy as np

from . import latent
from .ansatz import Ansatz, Params


def gate_list(ansatz: Ansatz, params: Params, z=None) -> list:
    """The circuit as ``(name, qubits, angle)`` tuples in order of application.

    Names are ``"x"``, ``"ry"``, ``"rx"``, ``"rxx"`` and ``"rz"``.  If a bitstring ``z`` is given, ``x`` gates that prepare
    ``|z>`` from ``|0...0>`` come first.  The ``rx`` and ``rxx`` gates commute with one another.
    """
    out, inp = np.asarray(params.out, dtype=float), np.asarray(params.inp, dtype=float)
    theta_x, theta_xx = np.asarray(params.theta_x, dtype=float), np.asarray(params.theta_xx, dtype=float)
    gates = []
    if z is not None:
        gates += [("x", (q,), None) for q in range(ansatz.n) if int(z[q])]
    gates += [("ry", (q,), float(inp[q])) for q in range(ansatz.n)]
    gates += [("rx", (q,), float(2 * theta_x[q])) for q in range(ansatz.n)]
    gates += [("rxx", (i, j), float(2 * t)) for (i, j), t in zip(ansatz.bonds, theta_xx)]
    gates += [("ry", (q,), float(out[q, 0])) for q in range(ansatz.n)]
    gates += [("rz", (q,), float(out[q, 1])) for q in range(ansatz.n)]
    return gates


def to_qasm(ansatz: Ansatz, params: Params, z=None, measure: bool = True) -> str:
    """OpenQASM 2.0 text of the circuit (the two-qubit gate is defined in the header as ``iqp_rxx``)."""
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";',
             "gate iqp_rxx(theta) a,b { h a; h b; cx a,b; rz(theta) b; cx a,b; h a; h b; }",
             f"qreg q[{ansatz.n}];"]
    if measure:
        lines.append(f"creg c[{ansatz.n}];")
    for name, qubits, angle in gate_list(ansatz, params, z):
        targets = ",".join(f"q[{q}]" for q in qubits)
        if name == "x":
            lines.append(f"x {targets};")
        else:
            lines.append(f"{'iqp_rxx' if name == 'rxx' else name}({angle:.17g}) {targets};")
    if measure:
        lines.append("measure q -> c;")
    return "\n".join(lines) + "\n"


def sample_inputs(params: Params, shots: int, key) -> np.ndarray:
    """``shots`` latent bitstrings (one input state per shot), shape ``(shots, n)``."""
    return np.asarray(latent.sample(params.bias, params.weights, shots, key))
