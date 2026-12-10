"""Writes golden.json: the output of Enis Olgac's original Structured.Dictionary parser
(Structured.Dictionary_patched2/ctg_parser.py) for the samples in this folder. The new HTML
front end must reproduce it.

    python make_golden.py <folder of Structured.Dictionary_patched2>
"""
import glob
import json
import os
import sys

sys.path.insert(0, sys.argv[1])
from ctg import integer_value          # noqa: E402
from ctg_parser import CTGHTMLParser   # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
out = {}
for path in sorted(glob.glob(os.path.join(here, "*.html"))):
    p = CTGHTMLParser()
    with open(path, encoding="utf-8") as fh:
        p.feed(fh.read())
    p.close()
    nodes = [p.root] + [c for (_, c, _) in p.edges]
    out[os.path.basename(path)] = {
        "q1": [integer_value(n) for n in p.tree.q1.to_list()],
        "tokens": [{
            "id": integer_value(n),
            "parent": None if n == p.root else integer_value(n[0]),
            "tag": "root" if n == p.root else next(tag for (_, c, tag) in p.edges if c == n),
            "cells": {str(k): v for k, v in sorted(p.get_pillar(n).items())},
        } for n in nodes],
        "xref": {f"{k}={v}": [integer_value(n) for n in ns] for (k, v), ns in sorted(p.attr_xref.items())},
    }
with open(os.path.join(here, "golden.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=1, ensure_ascii=False)
print("wrote", len(out), "documents")
