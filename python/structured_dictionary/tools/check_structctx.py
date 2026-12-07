"""Compares the model interface with structctx's own tree_mask and tree_positions on structctx's
data: the same tree is built both ways, and the token sequence, the attention mask and the
positions must be identical.

    python check_structctx.py <path to structctx (the folder holding the structctx package and data/)>

Needs numpy (for structctx) and triordinal-dtree.
"""
import glob
import json
import os
import sys

root = sys.argv[1]
sys.path.insert(0, root)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np                                                          # noqa: E402
from structctx.context import ANSWER, HEADER, QUERY, encode, tree_mask, tree_positions  # noqa: E402
from structctx.tree import tree_from_items                                  # noqa: E402

from triordinal.structured_dictionary import StructuredDictionary          # noqa: E402
from triordinal.structured_dictionary.model import build_view              # noqa: E402


def tok(text):
    return [sum(map(ord, w)) % 50000 for w in text.split()]


checked = 0
for f in sorted(glob.glob(os.path.join(root, "data", "*.json"))):
    with open(f, encoding="utf-8") as fh:
        data = json.load(fh)
    items = data.get("items") if isinstance(data, dict) else None
    if not items or "parent" not in items[0]:
        continue
    tree = tree_from_items(items)
    texts = {it["id"]: it["text"] for it in items}
    views = tree.views()
    order = sorted(views, key=lambda n: views[n][0])                        # Q1
    segs = [(HEADER, "header words here")] + [(n, texts[n]) for n in order] + \
           [(QUERY, "what is it"), (ANSWER, "an answer")]
    lay = encode(tok, segs, [])
    m1, p1 = tree_mask(lay, tree), tree_positions(lay, tree, order)

    sd, ids = StructuredDictionary(), {}
    for n in order:                                                         # parents first, children in order
        p = tree.parent[n]
        ids[n] = sd.open_context() if p is None else sd.add(ids[p])
        sd.set_cell(ids[n], 1, texts[n])
    v = build_view(sd, [ids[n] for n in order], tok, header=tok("header words here"))
    v = v.with_tail(tok("what is it") + tok("an answer"))

    same = (v.input_ids == lay.input_ids and (np.array(v.token_mask()) == m1).all()
            and (np.array(v.positions) == p1).all())
    print(f"{os.path.basename(f)}: {len(order)} items, {len(lay.input_ids)} tokens: "
          f"{'identical' if same else 'DIFFERENT'}")
    checked += 1
    if not same:
        sys.exit(1)
print("checked", checked, "data sets")
