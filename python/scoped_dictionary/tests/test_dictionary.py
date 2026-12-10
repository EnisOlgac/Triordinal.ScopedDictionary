"""Tests for ScopedDictionary, against a brute-force model of the same operations.

Needs triordinal-dtree (pip install triordinal-dtree).
"""

import json
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from triordinal.scoped_dictionary import (  # noqa: E402
    ScopedDictionary, address_of, is_active, parent_of, value,
)

ROOT = 1


class Model:
    """Contexts and tokens in plain Python: parent, ordered children, cells, definitions."""

    def __init__(self):
        self.contexts = []
        self.parent = {}
        self.kids = {}
        self.cells = {}
        self.defs = {}

    def add(self, t, parent, at=None):
        self.parent[t] = parent
        self.kids[t] = []
        self.cells[t] = {}
        self.defs[t] = {}
        if parent is None:
            self.contexts.append(t)
        elif at is None:
            self.kids[parent].append(t)
        else:
            self.kids[parent].insert(at, t)

    def subtree(self, t):
        out = [t]
        for k in self.kids[t]:
            out += self.subtree(k)
        return out

    def order(self):
        out = []
        for c in self.contexts:
            out += self.subtree(c)
        return out

    def ancestors(self, t):                      # self first, up to its context
        out = []
        while t is not None:
            out.append(t)
            t = self.parent[t]
        return out

    def remove(self, t):
        gone = self.subtree(t)
        p = self.parent[t]
        (self.contexts if p is None else self.kids[p]).remove(t)
        for x in gone:
            for d in (self.parent, self.kids, self.cells, self.defs):
                del d[x]
        return gone

    def move(self, t, p):
        self.kids[self.parent[t]].remove(t)
        self.kids[p].append(t)
        self.parent[t] = p


class TestScopedDictionary(unittest.TestCase):
    def test_contexts(self):
        sd = ScopedDictionary()
        self.assertEqual([sd.open_context(), sd.open_context(), sd.open_context()], [5, 85, 341])
        sd2 = ScopedDictionary()
        self.assertEqual(sd2.open_context(2), 341)           # equal numbers, equal ids
        self.assertEqual(sd2.open_context(), 5461)           # after the highest allocated
        with self.assertRaises(ValueError):
            sd2.open_context(2)
        self.assertEqual(sd.contexts, [5, 85, 341])

    def test_scoped_dictionary_example(self):
        # the same ids as Structured.Dictionary's parser: html 13 under 5, body 17, h1 11, 181, 725
        sd = ScopedDictionary()
        doc = sd.open_context()
        html = sd.add(doc, {1: "html"})
        body = sd.add(html, {1: "body"})
        h1s = [sd.add(body, {1: "h1"}) for _ in range(3)]
        self.assertEqual((doc, html, body, h1s), (5, 13, 17, [11, 181, 725]))
        self.assertEqual(sd.cells(body), {34: "body"})
        self.assertEqual(sd[2 * 11], "h1")
        with self.assertRaises(KeyError):
            sd[17]                                           # odd: a token, not a cell
        with self.assertRaises(KeyError):
            sd[4 * 11]                                       # no cell 2 at 11

    def test_lookup(self):
        sd = ScopedDictionary()
        c = sd.open_context()
        a = sd.add(c)
        b = sd.add(a)
        x = sd.add(b)
        sd.define(c, "owner", "Harbor")
        sd.define(b, "owner", "Atlas")
        self.assertEqual(sd.lookup(x, "owner"), "Atlas")
        self.assertEqual(sd.defined_at(x, "owner"), b)
        self.assertEqual(sd.lookup(a, "owner"), "Harbor")
        self.assertEqual(sd.lookup(a, "nothing", None), None)
        with self.assertRaises(KeyError):
            sd.lookup(a, "nothing")
        sd.move(x, a)                                        # lookup follows the current parent
        self.assertEqual(sd.lookup(x, "owner"), "Harbor")
        self.assertEqual(sd.birth_parent(x), b)              # the id keeps its birth
        self.assertEqual(sd.parent(x), a)

    def test_reopened_context_does_not_reuse_ids(self):
        sd = ScopedDictionary()
        c = sd.open_context(0)
        first = [sd.add(c) for _ in range(3)]
        sd.delete(c)
        self.assertEqual(sd.open_context(0), c)
        again = [sd.add(c) for _ in range(3)]
        self.assertFalse(set(first) & set(again))

    def test_portable_form(self):
        sd = ScopedDictionary()
        c = sd.open_context()
        a = sd.add(c, {1: "text", 2: "id/main"})
        b = sd.add(a)
        sd.define(a, "lang", "en")
        sd.add_before(b)
        sd.move(b, c)
        d = sd.open_context(3)
        sd.add(d)
        sd.delete(d)
        data = json.loads(json.dumps(sd.to_dict()))
        sd2 = ScopedDictionary.from_dict(data)
        self.assertEqual(sd2.reading_order(), sd.reading_order())
        self.assertEqual(sd2.to_dict(), sd.to_dict())
        self.assertEqual(sd2.add(a), sd.add(a))              # allocation continues the same way
        self.assertEqual(sd2.open_context(3), sd.open_context(3))
        self.assertEqual(sd2.add(d), sd.add(d))

    def test_portable_form_of_0_2_0(self):
        """Files written by 0.1.0 and 0.2.0 (named StructuredDictionary) still load."""
        sd = ScopedDictionary()
        c = sd.open_context()
        sd.add(c, {1: "text"})
        data = sd.to_dict()
        data["format"] = "triordinal.structured_dictionary/1"
        self.assertEqual(ScopedDictionary.from_dict(data).reading_order(), sd.reading_order())
        data["format"] = "something else"
        with self.assertRaises(ValueError):
            ScopedDictionary.from_dict(data)

    def test_random_against_model(self):
        for seed in range(30):
            self._random_run(seed, steps=300)

    def _random_run(self, seed, steps):
        rnd = random.Random(seed)
        sd, m = ScopedDictionary(), Model()
        born = {}                                            # id -> parent at creation
        ever = set()
        for step in range(steps):
            tokens = list(m.parent)
            nonctx = [t for t in tokens if m.parent[t] is not None]
            r = rnd.random()
            if not tokens or r < 0.04:
                t = sd.open_context()
                m.add(t, None)
                born[t] = ROOT
            elif r < 0.45:
                p = rnd.choice(tokens)
                t = sd.add(p)
                m.add(t, p)
                born[t] = p
            elif r < 0.55 and nonctx:
                s = rnd.choice(nonctx)
                p = m.parent[s]
                t = sd.add_after(s)
                m.add(t, p, m.kids[p].index(s) + 1)
                born[t] = p
            elif r < 0.62 and nonctx:
                s = rnd.choice(nonctx)
                p = m.parent[s]
                t = sd.add_before(s)
                m.add(t, p, m.kids[p].index(s))
                born[t] = p
            elif r < 0.72 and nonctx:
                t, p = rnd.choice(nonctx), rnd.choice(tokens)
                if p in m.subtree(t):
                    with self.assertRaises(ValueError):
                        sd.move(t, p)
                else:
                    sd.move(t, p)
                    m.move(t, p)
                continue
            elif r < 0.78 and tokens:
                t = rnd.choice(nonctx if nonctx and rnd.random() < 0.9 else tokens)
                self.assertEqual(sd.delete(t), m.remove(t))
                continue
            elif r < 0.9:
                t = rnd.choice(tokens)
                name, val = f"n{rnd.randrange(5)}", step
                sd.define(t, name, val)
                m.defs[t][name] = val
                continue
            else:
                t = rnd.choice(tokens)
                e, val = rnd.randrange(1, 6), step
                n = sd.set_cell(t, e, val)
                self.assertEqual(n, t << e)
                m.cells[t][e] = val
                continue
            # a new id: unique for ever, active, and its parent is the one it was created under
            self.assertNotIn(t, ever)
            ever.add(t)
            self.assertTrue(is_active(t))
            self.assertEqual(parent_of(t), born[t])
            self.assertEqual(value(address_of(t)), t)
            if step % 10 == 0:
                self._compare(sd, m, rnd)
        self._compare(sd, m, rnd)

    def _compare(self, sd, m, rnd):
        self.assertEqual(sd.reading_order(), m.order())
        self.assertEqual(sd.contexts, m.contexts)
        self.assertEqual(len(sd), len(m.parent))
        tokens = list(m.parent)
        for t in tokens:
            self.assertEqual(sd.parent(t), m.parent[t])
            self.assertEqual(sd.children(t), m.kids[t])
            anc = m.ancestors(t)
            self.assertEqual(sd.context_of(t), anc[-1])
            self.assertEqual(sd.depth(t), len(anc) - 1)
            self.assertEqual(sd.cells(t), {t << e: v for e, v in sorted(m.cells[t].items())})
            for name in ("n0", "n1", "n2", "n3", "n4"):
                want = next((m.defs[a][name] for a in anc if name in m.defs[a]), None)
                self.assertEqual(sd.lookup(t, name, None), want)
        if not tokens:
            return
        for _ in range(50):
            u, v = rnd.choice(tokens), rnd.choice(tokens)
            self.assertEqual(sd.is_ancestor(u, v), u != v and u in m.ancestors(v))
        for k in (1, 2, 5):
            for _ in range(20):
                group = [rnd.choice(tokens) for _ in range(k)]
                common = set(m.ancestors(group[0]))
                for g in group[1:]:
                    common &= set(m.ancestors(g))
                want = next((a for a in m.ancestors(group[0]) if a in common), None)
                self.assertEqual(sd.common_ancestor(group), want)


if __name__ == "__main__":
    unittest.main()
