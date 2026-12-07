"""The HTML front end against the original Structured.Dictionary parser (data/golden.json, written
by data/make_golden.py from Enis Olgac's ctg_parser.py). Needs triordinal-dtree."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from triordinal.structured_dictionary import StructuredDictionary  # noqa: E402
from triordinal.structured_dictionary.html import parse_html       # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
GOLDEN = json.loads((DATA / "golden.json").read_text(encoding="utf-8"))


class TestHTML(unittest.TestCase):
    def test_same_as_original_parser(self):
        for name, want in GOLDEN.items():
            with self.subTest(document=name):
                doc = parse_html((DATA / name).read_text(encoding="utf-8"))
                self.assertEqual(doc.tokens(), want["q1"])
                got = [{
                    "id": t,
                    "parent": None if t == doc.root else doc.sd.parent(t),
                    "tag": doc.tag(t),
                    "cells": {str(k): v for k, v in doc.sd.cells(t).items()},
                } for t in doc.tokens()]
                self.assertEqual(sorted(got, key=lambda r: r["id"]),
                                 sorted(want["tokens"], key=lambda r: r["id"]))
                xref = {f"{k}={v}": ts for (k, v), ts in sorted(doc.xref.items())}
                self.assertEqual(xref, want["xref"])

    def test_queries(self):
        doc = parse_html((DATA / "Test.4.html").read_text(encoding="utf-8"))
        main = doc.find_by_id("main")
        self.assertEqual(doc.tag(main), "div")
        self.assertEqual(doc.attributes(main), ["id/main", "class/content wide"])
        items = doc.find_by_class("item")
        self.assertEqual([doc.text(t) for t in items], ["one", "two <span>inline</span>", "three"])
        self.assertEqual(doc.sd.common_ancestor(items), doc.sd.parent(items[0]))   # the ul
        self.assertTrue(all(doc.sd.is_ancestor(main, t) for t in items))
        self.assertEqual(doc.find_by_attr_key("data-x"), [items[2]])
        self.assertIsNone(doc.find_by_id("nothing"))
        self.assertIsNone(doc.text(main))                               # the div has no text of its own

    def test_two_documents_in_one_dictionary(self):
        sd = StructuredDictionary()
        a = parse_html((DATA / "Test.1.html").read_text(encoding="utf-8"), sd)
        b = parse_html((DATA / "Test.1.html").read_text(encoding="utf-8"), sd)
        self.assertEqual((a.root, b.root), (5, 85))
        self.assertEqual(len(a.tokens()), len(b.tokens()))
        self.assertFalse(set(a.tokens()) & set(b.tokens()))           # disjoint ids
        self.assertIsNone(sd.common_ancestor([a.tokens()[-1], b.tokens()[-1]]))
        # the same document as context 1 in a fresh dictionary gets the same ids as b
        c = parse_html((DATA / "Test.1.html").read_text(encoding="utf-8"), context=1)
        self.assertEqual(c.tokens(), b.tokens())
        self.assertEqual([c.sd.cells(t) for t in c.tokens()], [sd.cells(t) for t in b.tokens()])


if __name__ == "__main__":
    unittest.main()
