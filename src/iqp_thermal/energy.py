"""Closed-form energy of the ansatz for one- and two-qubit Pauli Hamiltonians.

For a latent bitstring ``z`` the branch state is ``U|z>`` with ``U = V_out W V_in``.  The energy
``e(z) = <z|U^dag H U|z>`` is evaluated exactly, with no sampling of the circuit output and no ``2^n`` object:

1. ``V_out`` turns each Pauli letter into a combination of at most three letters, so a two-qubit term becomes at most nine
   Pauli strings on the same two sites (coefficients are smooth functions of the ``V_out`` angles).
2. ``W`` is diagonal in the X basis.  Conjugating a Pauli string by ``W`` only involves the gates that touch a site where the
   string carries Y or Z, so the result is a product of single-qubit factors over those sites and their neighbours in the
   gate graph (a "star").
3. ``V_in|z>`` is a product state, so the expectation value factorizes.

A string with Y or Z on ``v`` sites costs ``2^(v-1)`` products, each over the neighbours of those sites: the cost of one
Hamiltonian term is proportional to the degree of the gate graph.  Terms on more than two qubits are not implemented.
"""
from __future__ import annotations

import itertools

import jax
import jax.numpy as jnp
import numpy as np

from .ansatz import Ansatz, Params
from .hamiltonian import SpinHamiltonian

jax.config.update("jax_enable_x64", True)

_INDEX = {"X": 0, "Y": 1, "Z": 2}
_HAS_X = (True, True, False)      # letter index -> string has an X part on that site
_HAS_Z = (False, True, True)      # letter index -> string has a Z part (site is flipped in the X basis)
# U^dag sigma_P U = sum_a R[a, P] sigma_a for U = Rz(g) Ry(b).  R[Y, Z] vanishes identically, so Z never acquires a Y part.
_COMPONENTS = {"X": (0, 1, 2), "Y": (0, 1, 2), "Z": (0, 2)}


def _adjoint_ry(b):
    c, s, o, z = jnp.cos(b), jnp.sin(b), jnp.ones_like(b), jnp.zeros_like(b)
    return jnp.stack([jnp.stack([c, z, -s], -1), jnp.stack([z, o, z], -1), jnp.stack([s, z, c], -1)], -2)


def _adjoint_rz(g):
    c, s, o, z = jnp.cos(g), jnp.sin(g), jnp.ones_like(g), jnp.zeros_like(g)
    return jnp.stack([jnp.stack([c, s, z], -1), jnp.stack([-s, c, z], -1), jnp.stack([z, z, o], -1)], -2)


def _adjoint_rx(a):
    c, s, o, z = jnp.cos(a), jnp.sin(a), jnp.ones_like(a), jnp.zeros_like(a)
    return jnp.stack([jnp.stack([o, z, z], -1), jnp.stack([z, c, s], -1), jnp.stack([z, -s, c], -1)], -2)


def output_rotation(out):
    """``R[i, a, P]`` with ``V_out,i^dag sigma_P V_out,i = sum_a R[i, a, P] sigma_a`` (letters ordered X, Y, Z)."""
    return _adjoint_ry(out[:, 0]) @ _adjoint_rz(out[:, 1])


def _pad(rows, fill=0):
    width = max((len(r) for r in rows), default=0)
    width = max(width, 1)
    values = np.full((len(rows), width), fill, dtype=int)
    valid = np.zeros((len(rows), width), dtype=bool)
    for k, row in enumerate(rows):
        values[k, : len(row)] = row
        valid[k, : len(row)] = True
    return values, valid


class EnergyModel:
    """Energies ``<z|U^dag H U|z>`` of the ansatz branches, per bitstring or per Hamiltonian term.

    Parameters
    ----------
    hamiltonian : :class:`~iqp_thermal.hamiltonian.SpinHamiltonian`
    ansatz : :class:`~iqp_thermal.ansatz.Ansatz`, default ``Ansatz.from_hamiltonian(hamiltonian)``
    """

    def __init__(self, hamiltonian: SpinHamiltonian, ansatz: Ansatz | None = None):
        ansatz = Ansatz.from_hamiltonian(hamiltonian) if ansatz is None else ansatz
        if ansatz.n != hamiltonian.n:
            raise ValueError("Hamiltonian and ansatz act on different numbers of qubits")
        self.hamiltonian, self.ansatz, self.n = hamiltonian, ansatz, hamiltonian.n
        self.num_terms = len(hamiltonian)
        self._bond_i = jnp.asarray([b[0] for b in ansatz.bonds], dtype=int)
        self._bond_j = jnp.asarray([b[1] for b in ansatz.bonds], dtype=int)
        self._build_tables()
        self._build_separable_tables()
        #: ``per_string(params, z)`` -> energies ``<z|U^dag H U|z>``, shape ``(batch,)``; ``z`` is ``(batch, n)`` of 0 / 1.
        self.per_string = jax.jit(self._per_string)
        #: ``per_term(params, z)`` -> expectation of every Hamiltonian term (coefficient included), shape ``(batch, terms)``.
        self.per_term = jax.jit(self._per_term)
        #: ``per_string_separable(params, z)`` -> same as ``per_string`` when ``theta_xx == 0`` (cheaper).
        self.per_string_separable = jax.jit(self._per_string_separable)

    # ------------------------------------------------------------------ static tables
    def _build_tables(self):
        adj = self.ansatz.neighbours
        groups = {0: [], 1: [], 2: []}
        for parent, term in enumerate(self.hamiltonian.terms):
            letters = [_INDEX[p] for p in term.paulis]
            for comps in itertools.product(*(_COMPONENTS[p] for p in term.paulis)):
                flipped = [q for q, a in zip(term.sites, comps) if _HAS_Z[a]]
                row = dict(parent=parent, c=term.coefficient, sites=term.sites, comps=comps, letters=letters,
                           ny=sum(a == 1 for a in comps))
                groups[len(flipped)].append(row)

        def common(rows):
            two = np.array([len(r["sites"]) == 2 for r in rows], dtype=bool)
            first = lambda key: np.array([r[key][0] for r in rows], dtype=int)
            second = lambda key: np.array([r[key][1] if len(r[key]) == 2 else 0 for r in rows], dtype=int)
            return dict(parent=jnp.asarray([r["parent"] for r in rows], dtype=int),
                        c=jnp.asarray([r["c"] for r in rows], dtype=float),
                        phase=jnp.asarray([(-1j) ** r["ny"] for r in rows]),
                        qi=jnp.asarray(first("sites")), ai=jnp.asarray(first("comps")), pi=jnp.asarray(first("letters")),
                        qj=jnp.asarray(second("sites")), aj=jnp.asarray(second("comps")), pj=jnp.asarray(second("letters")),
                        two=jnp.asarray(two))

        self._g0 = self._g1 = self._g2 = None
        if groups[0]:                                   # only X letters: a product of <X> over the sites of the string
            rows = groups[0]
            sites, valid = _pad([list(r["sites"]) for r in rows])
            self._g0 = dict(common(rows), sites=jnp.asarray(sites), valid=jnp.asarray(valid))
        if groups[1]:                                   # one flipped site (the centre); the other site, if any, carries X
            rows = groups[1]
            centre, gather, xslot = [], [], []
            for r in rows:
                c = next(q for q, a in zip(r["sites"], r["comps"]) if _HAS_Z[a])
                other = [q for q in r["sites"] if q != c]
                nb = list(adj[c])
                if other and other[0] not in nb:
                    nb.append(other[0])                 # not a neighbour: zero gate angle, contributes <X> only
                centre.append(c)
                gather.append(nb)
                xslot.append(nb.index(other[0]) if other else -1)
            nbr, valid = _pad(gather)
            slots = np.arange(nbr.shape[1])[None, :] == np.asarray(xslot)[:, None]
            self._g1 = dict(common(rows), centre=jnp.asarray(centre, dtype=int), nbr=jnp.asarray(nbr),
                            valid=jnp.asarray(valid), xslot=jnp.asarray(slots))
        if groups[2]:                                   # both sites flipped
            rows = groups[2]
            a = np.array([r["sites"][0] for r in rows], dtype=int)
            b = np.array([r["sites"][1] for r in rows], dtype=int)
            gather = [sorted((set(adj[x]) | set(adj[y])) - {x, y}) for x, y in zip(a, b)]
            nbr, valid = _pad(gather)
            b_has_x = np.array([_HAS_X[r["comps"][1]] for r in rows], dtype=bool)
            self._g2 = dict(common(rows), a=jnp.asarray(a), b=jnp.asarray(b), nbr=jnp.asarray(nbr),
                            valid=jnp.asarray(valid), b_has_x=jnp.asarray(b_has_x))

    def _build_separable_tables(self):
        terms = self.hamiltonian.terms
        self._sep = dict(
            c=jnp.asarray([t.coefficient for t in terms], dtype=float),
            qi=jnp.asarray([t.sites[0] for t in terms], dtype=int),
            pi=jnp.asarray([_INDEX[t.paulis[0]] for t in terms], dtype=int),
            qj=jnp.asarray([t.sites[-1] for t in terms], dtype=int),
            pj=jnp.asarray([_INDEX[t.paulis[-1]] for t in terms], dtype=int),
            two=jnp.asarray([len(t.sites) == 2 for t in terms], dtype=bool))

    # ------------------------------------------------------------------ kernels
    def _gate_table(self, theta_xx):
        table = jnp.zeros((self.n, self.n)).at[self._bond_i, self._bond_j].set(theta_xx)
        return table + table.T

    @staticmethod
    def _coefficients(g, rot):
        first = rot[g["qi"], g["ai"], g["pi"]]
        second = jnp.where(g["two"], rot[g["qj"], g["aj"], g["pj"]], 1.0)
        return g["c"] * first * second

    def _contributions(self, params: Params, z):
        """List of ``(parent, values)``: ``values[batch, string]`` real contributions of the dressed Pauli strings."""
        th1, th2 = params.theta_x, self._gate_table(params.theta_xx)
        rot = output_rotation(params.out)
        sign = 1.0 - 2.0 * z                                           # (batch, n)
        m = sign * jnp.sin(params.inp)[None, :]                        # <X_j> of V_in|z>
        f = 0.5 * sign * jnp.cos(params.inp)[None, :]                  # <+|V_in|z><z|V_in^dag|-> (real in this gauge)
        out = []
        if self._g0 is not None:
            g = self._g0
            prod = jnp.prod(jnp.where(g["valid"][None], m[:, g["sites"]], 1.0), axis=2)
            out.append((g["parent"], self._coefficients(g, rot)[None] * prod))
        if self._g1 is not None:
            g = self._g1
            c = g["centre"]
            h = 2.0 * th2[c[:, None], g["nbr"]]                         # (strings, slots)
            mg = m[:, g["nbr"]]                                         # (batch, strings, slots)
            cos, sin = jnp.cos(h)[None], jnp.sin(h)[None]
            factor = jnp.where(g["xslot"][None], mg * cos - 1j * sin, cos - 1j * mg * sin)
            factor = jnp.where(g["valid"][None], factor, 1.0 + 0j)
            acc = f[:, c] * jnp.exp(-2j * th1[c])[None] * jnp.prod(factor, axis=2)
            out.append((g["parent"], 2.0 * jnp.real((self._coefficients(g, rot) * g["phase"])[None] * acc)))
        if self._g2 is not None:
            g = self._g2
            a, b = g["a"], g["b"]
            tha, thb = th2[a[:, None], g["nbr"]], th2[b[:, None], g["nbr"]]
            mg = m[:, g["nbr"]]
            acc = 0.0
            for sb in (1.0, -1.0):
                h = 2.0 * tha + 2.0 * sb * thb
                factor = jnp.where(g["valid"][None], jnp.cos(h)[None] - 1j * mg * jnp.sin(h)[None], 1.0 + 0j)
                weight = jnp.where(g["b_has_x"], sb, 1.0) * jnp.exp(-2j * (th1[a] + sb * th1[b]))
                acc = acc + f[:, a] * f[:, b] * weight[None] * jnp.prod(factor, axis=2)
            out.append((g["parent"], 2.0 * jnp.real((self._coefficients(g, rot) * g["phase"])[None] * acc)))
        return out

    def _per_string(self, params: Params, z):
        return sum(jnp.sum(values, axis=1) for _, values in self._contributions(params, z))

    def _per_term(self, params: Params, z):
        total = jnp.zeros((self.num_terms, z.shape[0]))
        for parent, values in self._contributions(params, z):
            total = total + jax.ops.segment_sum(values.T, parent, num_segments=self.num_terms)
        return total.T

    def _per_string_separable(self, params: Params, z):
        """Same energy when every two-qubit gate angle is zero (each branch is then a product state)."""
        bloch = (_adjoint_ry(params.inp) @ _adjoint_rx(2.0 * params.theta_x) @ output_rotation(params.out))[:, 2, :]
        sign = 1.0 - 2.0 * z
        s = self._sep
        first = sign[:, s["qi"]] * bloch[s["qi"], s["pi"]][None]
        second = jnp.where(s["two"][None], sign[:, s["qj"]] * bloch[s["qj"], s["pj"]][None], 1.0)
        return jnp.sum(s["c"][None] * first * second, axis=1)
