"""CTG addresses: identities of tokens in the Canonical Triple-Graph.

Reference: E. Olgac, "The Canonical Triple-Graph: A Structural Organization of the Positive
Integers", preprint, Zenodo, 2026, https://doi.org/10.5281/zenodo.17909390.

Nodes
-----
An odd m not divisible by 3 is *active*. For an active m and an exponent v >= 1 with
2^v m = 1 (mod 3), the odd integer e(m, v) = (2^v m - 1) / 3 is a child of m (the binary form,
Remark 2.3 of the paper). The admissible exponents are the even v when m = 1 (mod 3) and the odd
v when m = 2 (mod 3); for the root 1, v = 2 gives 1 itself and is excluded, so its children start
at v = 4. Consecutive children of m satisfy e(m, v + 2) = 4 e(m, v) + 1. Children divisible by 3
are inactive (leaves of the CTG); a node that may get children of its own skips them.

Every odd n other than 1 has exactly one parent, (3n + 1) >> tzcnt(3n + 1), and its exponent is
tzcnt(3n + 1): computed with shifts and adds only.

An *address* is the nested pair (parent address, v), down to the root ``ROOT`` (= 1); its integer
value is computed on demand (``value``). Following Structured.Dictionary, the address is the
identity; the integer is its compact form.

Pillars
-------
The even integers above an odd v are its pillar, the cells 2^e v, e >= 1 (Section 9). The cell
(v, e) has the integer v << e; an integer t decodes as v = t >> tzcnt(t), e = tzcnt(t).
"""

from __future__ import annotations

from typing import Iterator, Tuple, Union

ROOT = 1
Address = Union[int, Tuple["Address", int]]      # ROOT, or (parent address, exponent)


def _tzcnt(t: int) -> int:
    return (t & -t).bit_length() - 1


def is_active(n: int) -> bool:
    """An odd not divisible by 3: it has children in the CTG."""
    return n > 0 and n & 1 == 1 and n % 3 != 0


def parent_of(n: int) -> int:
    """The parent of the odd n != 1: (3n + 1) >> tzcnt(3n + 1)."""
    if n <= 1 or n & 1 == 0:
        raise ValueError(f"{n} has no parent (it must be an odd integer > 1)")
    t = (n << 1) + n + 1
    return t >> _tzcnt(t)


def exponent_of(n: int) -> int:
    """The exponent v of the odd n != 1 in its parent's block: tzcnt(3n + 1)."""
    if n <= 1 or n & 1 == 0:
        raise ValueError(f"{n} has no parent (it must be an odd integer > 1)")
    return _tzcnt((n << 1) + n + 1)


def child_of(m: int, v: int) -> int:
    """e(m, v) = (2^v m - 1) / 3 for an active m and an admissible exponent v."""
    if not is_active(m) and m != ROOT:
        raise ValueError(f"{m} is not active and has no children")
    num = (m << v) - 1
    if v < 1 or num % 3 != 0 or (m == ROOT and v == 2):
        raise ValueError(f"exponent {v} is not admissible for {m}")
    return num // 3


def first_exponent(m: int) -> int:
    """The first admissible exponent of the active m (the root: 4)."""
    if m == ROOT:
        return 4
    if not is_active(m):
        raise ValueError(f"{m} is not active and has no children")
    return 2 if m % 3 == 1 else 1


def children_exponents(m: int, after: int = 0, active_only: bool = True) -> Iterator[int]:
    """The admissible exponents of m greater than ``after``, in order (step 2); with
    ``active_only`` those whose child is inactive are skipped."""
    v = first_exponent(m)
    while v <= after:
        v += 2
    while True:
        if not active_only or child_of(m, v) % 3 != 0:
            yield v
        v += 2


def next_exponent(m: int, last: int = 0) -> int:
    """The exponent of the next active child of m after the one with exponent ``last``
    (0: the first)."""
    return next(children_exponents(m, last))


def value(address: Address) -> int:
    """The integer of an address."""
    path = []
    while not isinstance(address, int):
        address, v = address
        path.append(v)
    n = address
    for v in reversed(path):
        n = child_of(n, v)
    return n


def address_of(n: int) -> Address:
    """The address of the odd n, by walking inward to the root. Terminates for every n whose
    ancestor chain reaches 1 (every n allocated outward from the root does)."""
    if n == ROOT:
        return ROOT
    path = []
    while n != ROOT:
        path.append(exponent_of(n))
        n = parent_of(n)
    a: Address = ROOT
    for v in reversed(path):
        a = (a, v)
    return a


def depth(address: Address) -> int:
    d = 0
    while not isinstance(address, int):
        address = address[0]
        d += 1
    return d


def block_index(n: int) -> int:
    """The index j of the odd n != 1 in its parent's block, counted from the header (j = 0),
    inactive entries included: (v - first exponent) / 2. In base 4, j is the number of letters 1
    that follow the header word (Proposition 7.4 of the paper)."""
    return (exponent_of(n) - first_exponent(parent_of(n))) // 2


def roots() -> Iterator[Address]:
    """Addresses for separate contexts: the active children of the root, (1, 4), (1, 8), (1, 10),
    (1, 14), ... with the values 5, 85, 341, 5461, ..."""
    for v in children_exponents(ROOT):
        yield (ROOT, v)


# -- pillars -------------------------------------------------------------------------------------

def cell(v: int, e: int) -> int:
    """The integer of pillar cell e >= 1 above the odd v: v << e."""
    if v & 1 == 0 or e < 1:
        raise ValueError("a pillar cell needs an odd v and e >= 1")
    return v << e


def decode(t: int) -> Tuple[int, int]:
    """The odd v and pillar index e of a positive integer t (e = 0: t is the odd v itself)."""
    if t <= 0:
        raise ValueError("a positive integer is required")
    e = _tzcnt(t)
    return t >> e, e
