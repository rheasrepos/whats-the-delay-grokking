"""Finite groups used in the project. Each group exposes:
    n          : order of the group
    mul(a, b)  : index of a*b  (vectorized over numpy int arrays)
    table      : (n, n) int array, table[a, b] = a*b
    name
"""

import itertools
import numpy as np


class CyclicGroup:
    """Z_p under addition mod p. Elements are 0..p-1."""

    def __init__(self, p: int):
        self.p = p
        self.n = p
        self.name = f"zp{p}"
        a = np.arange(p)
        self.table = (a[:, None] + a[None, :]) % p

    def mul(self, a, b):
        return (a + b) % self.p


class MultiplicativeGroup:
    """Z_p^* under multiplication mod p (p prime). Elements are 1..p-1, stored at index a-1, so n = p-1.
    Fourier structure over the TOKEN INDEX is misaligned with the task (the group is cyclic in the discrete log, not
    in a); rules 28 and 35 use it (planned as 'rule 26' on Nov 22, a number later given to Barlow R): the task where a
    hard-coded index-Fourier projection should fail."""

    def __init__(self, p: int):
        self.p = p
        self.n = p - 1
        self.name = f"zpmul{p}"
        a = np.arange(1, p)
        self.table = ((a[:, None] * a[None, :]) % p) - 1

    def mul(self, a, b):
        return ((a + 1) * (b + 1) % self.p) - 1


class SymmetricGroup:
    """S_k under composition. Elements indexed 0..k!-1 in lexicographic order of permutations.
    (g*h)(x) = g(h(x))  — apply h first, then g (matches Chughtai et al.)."""

    def __init__(self, k: int):
        self.k = k
        self.perms = np.array(list(itertools.permutations(range(k))))  # (n, k)
        self.n = len(self.perms)
        self.name = f"s{k}"
        index = {tuple(p): i for i, p in enumerate(self.perms)}
        self.table = np.zeros((self.n, self.n), dtype=np.int64)
        for i, g in enumerate(self.perms):
            for j, h in enumerate(self.perms):
                self.table[i, j] = index[tuple(g[h])]

    def mul(self, a, b):
        return self.table[a, b]


def make_group(kind: str, p: int = 113):
    if kind == "zp":
        return CyclicGroup(p)
    if kind == "zpmul":
        return MultiplicativeGroup(p)
    if kind == "s5":
        return SymmetricGroup(5)
    if kind == "s4":
        return SymmetricGroup(4)
    raise ValueError(kind)
