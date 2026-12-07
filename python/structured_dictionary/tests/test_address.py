"""Tests for the CTG address layer."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from triordinal.structured_dictionary import (  # noqa: E402
    ROOT, address_of, cell, child_of, decode, depth, exponent_of, is_active, next_exponent,
    parent_of, roots, value,
)


class TestAddress(unittest.TestCase):
    def test_root_block(self):
        # (4^k - 1) / 3: the repunits 11, 111, 1111 in base 4
        self.assertEqual([child_of(ROOT, v) for v in (4, 6, 8, 10)], [5, 21, 85, 341])
        self.assertEqual([value(a) for a, _ in zip(roots(), range(4))], [5, 85, 341, 5461])

    def test_first_children_skip_leaves(self):
        # Structured.Dictionary's example: children of 5 are 13, 53, 853 (3 and 213 are leaves)
        out, v = [], 0
        for _ in range(3):
            v = next_exponent(5, v)
            out.append(child_of(5, v))
        self.assertEqual(out, [13, 53, 853])
        # the three h1 under 17: 11, 181, 725 (45 is a leaf)
        out, v = [], 0
        for _ in range(3):
            v = next_exponent(17, v)
            out.append(child_of(17, v))
        self.assertEqual(out, [11, 181, 725])

    def test_parent_and_exponent_invert_child(self):
        for m in range(1, 2000, 2):
            if not is_active(m) and m != ROOT:
                continue
            v = 0
            for _ in range(6):
                v = next_exponent(m, v)
                n = child_of(m, v)
                self.assertEqual(parent_of(n), m)
                self.assertEqual(exponent_of(n), v)
                self.assertTrue(is_active(n))

    def test_address_roundtrip(self):
        a = ROOT
        for _ in range(40):                      # a path of first active children
            a = (a, next_exponent(value(a)))
        self.assertEqual(depth(a), 40)
        self.assertEqual(address_of(value(a)), a)
        for n in range(3, 3000, 2):              # all odds below 3000 (verified to reach 1)
            self.assertEqual(value(address_of(n)), n)

    def test_sibling_step(self):
        for m in (1, 5, 7, 13, 17):
            v = next_exponent(m)
            self.assertEqual(child_of(m, v + 2), 4 * child_of(m, v) + 1)

    def test_pillar(self):
        seen = set()
        for t in range(1, 1 << 14):
            v, e = decode(t)
            self.assertEqual(v & 1, 1)
            self.assertEqual(t if e == 0 else cell(v, e), t)
            seen.add((v, e))
        self.assertEqual(len(seen), (1 << 14) - 1)

    def test_errors(self):
        with self.assertRaises(ValueError):
            child_of(3, 1)                       # 3 is a leaf
        with self.assertRaises(ValueError):
            child_of(5, 2)                       # 5 = 2 (mod 3): odd exponents only
        with self.assertRaises(ValueError):
            child_of(ROOT, 2)                    # the excluded self-loop
        with self.assertRaises(ValueError):
            parent_of(1)


if __name__ == "__main__":
    unittest.main()
