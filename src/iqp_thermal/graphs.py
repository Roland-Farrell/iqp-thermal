"""Interaction graphs and coupling distributions.

Every function returns ``bonds``: a list of pairs ``(i, j)`` with ``i < j``.
"""
from __future__ import annotations

import numpy as np


def chain(n: int) -> list:
    """Open chain."""
    return [(i, i + 1) for i in range(n - 1)]


def ring(n: int) -> list:
    """Periodic chain."""
    if n < 3:
        raise ValueError("a ring needs at least three sites")
    return sorted((min(i, (i + 1) % n), max(i, (i + 1) % n)) for i in range(n))


def square_lattice(lx: int, ly: int, periodic: bool = True) -> list:
    """Square lattice with site index ``x + lx * y``; a torus if ``periodic``."""
    site = lambda x, y: (x % lx) + lx * (y % ly)
    bonds = set()
    for y in range(ly):
        for x in range(lx):
            for dx, dy in ((1, 0), (0, 1)):
                if not periodic and (x + dx >= lx or y + dy >= ly):
                    continue
                a, b = site(x, y), site(x + dx, y + dy)
                if a != b:
                    bonds.add((min(a, b), max(a, b)))
    return sorted(bonds)


def complete(n: int) -> list:
    """All pairs."""
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def random_regular(n: int, k: int, seed: int = 0) -> list:
    """A random ``k``-regular simple graph on ``n`` vertices (pairing of stubs with restarts, Steger-Wormald style)."""
    if (n * k) % 2 or not 0 <= k < n:
        raise ValueError("need 0 <= k < n and n * k even")
    if k == n - 1:
        return complete(n)
    rng = np.random.default_rng(seed)
    while True:
        edges = set()
        stubs = np.repeat(np.arange(n), k)
        while len(stubs):
            rng.shuffle(stubs)
            left = []
            for a, b in zip(stubs[0::2].tolist(), stubs[1::2].tolist()):
                a, b = min(a, b), max(a, b)
                if a != b and (a, b) not in edges:
                    edges.add((a, b))
                else:
                    left += [a, b]
            if len(left) == len(stubs):       # no pair was placed: can any remaining pair still be placed?
                nodes = sorted(set(left))
                if not any((u, v) not in edges for i, u in enumerate(nodes) for v in nodes[i + 1:]):
                    break
            stubs = np.asarray(left, dtype=int)
        else:
            return sorted(edges)


def gaussian_couplings(bonds, seed: int = 0, scale: float = 1.0) -> np.ndarray:
    """Independent couplings ``J ~ scale * N(0, 1)``, one per bond."""
    return scale * np.random.default_rng(seed).normal(size=len(bonds))


def bimodal_couplings(bonds, seed: int = 0, scale: float = 1.0) -> np.ndarray:
    """Independent couplings ``J = +scale`` or ``-scale`` with equal probability, one per bond."""
    return scale * np.random.default_rng(seed).choice([-1.0, 1.0], size=len(bonds))
