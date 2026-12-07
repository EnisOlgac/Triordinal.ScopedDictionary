"""Tests for the model interface. Needs triordinal-dtree."""

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from triordinal.structured_dictionary import StructuredDictionary, block_index  # noqa: E402
from triordinal.structured_dictionary.html import parse_html                    # noqa: E402
from triordinal.structured_dictionary.model import HEADER, TAIL, build_view, path, scope  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"


def toy_tokenize(text):
    """One model token per word; ids from a fixed hash so equal words get equal ids."""
    return [sum(map(ord, w)) % 50000 for w in text.split()]


def random_dictionary(seed, n=60):
    rnd = random.Random(seed)
    sd = StructuredDictionary()
    tokens = [sd.open_context(), sd.open_context()]
    for i in range(n):
        t = sd.add(rnd.choice(tokens), {1: " ".join(f"w{rnd.randrange(9)}" for _ in range(rnd.randrange(0, 4)))})
        tokens.append(t)
    for _ in range(10):                                    # some moves, so current != birth
        t, p = rnd.choice(tokens[2:]), rnd.choice(tokens)
        if t != p and not sd.is_ancestor(t, p):
            sd.move(t, p)
    return sd, tokens, rnd


class TestModelView(unittest.TestCase):
    def test_mask_and_positions_against_their_definition(self):
        for seed in range(25):
            sd, tokens, rnd = random_dictionary(seed)
            sel = rnd.sample(tokens, rnd.randrange(1, len(tokens)))
            header = [1, 2, 3][:rnd.randrange(0, 4)]
            view = build_view(sd, sel, toy_tokenize, header=header).with_tail([7, 8])
            # segments are the selection in reading order
            self.assertEqual([s.token for s in view.segments],
                             [t for t in sd.reading_order() if t in set(sel)])
            seg_tok = {i: s.token for i, s in enumerate(view.segments)}
            L = len(view.input_ids)
            mask = view.token_mask()
            for a in range(L):
                for b in range(L):
                    sa, sb = view.segment_of[a], view.segment_of[b]
                    want = b <= a and (
                        sa in (HEADER, TAIL) or sb == HEADER
                        or (sb not in (HEADER, TAIL) and (sb == sa or sd.is_ancestor(seg_tok[sb], seg_tok[sa]))))
                    self.assertEqual(mask[a][b], want, (seed, a, b))
            # positions: header length + lengths of all selected proper ancestors
            for i, s in enumerate(view.segments):
                anc = [k for k, o in enumerate(view.segments) if sd.is_ancestor(o.token, s.token)]
                self.assertEqual(s.position, len(header) + sum(view.segments[k].length for k in anc))
                self.assertEqual(s.depth, len(anc))
                self.assertEqual(view.positions[s.start:s.start + s.length],
                                 list(range(s.position, s.position + s.length)))
                self.assertEqual(view.visible(i), sorted(anc + [i]))
            end = max([len(header)] + [s.position + s.length for s in view.segments])
            self.assertEqual(view.positions[view.tail_start:], [end, end + 1])
            self.assertEqual(view.positions[:len(header)], list(range(len(header))))

    def test_block_positions(self):
        for seed in range(15):
            sd, tokens, rnd = random_dictionary(seed)
            sel = rnd.sample(tokens, rnd.randrange(1, len(tokens)))
            header = [1, 2][:rnd.randrange(0, 3)]
            tree = build_view(sd, sel, toy_tokenize, header=header)
            block = build_view(sd, sel, toy_tokenize, header=header, positions="block", gap=7)
            self.assertEqual(block.input_ids, tree.input_ids)
            self.assertEqual(block.token_mask(), tree.token_mask())         # only the positions change
            for i, s in enumerate(block.segments):
                anc = [k for k in block.visible(i)[:-1]]
                want = len(header) + sum(block.segments[k].length for k in anc) \
                    + 7 * sum(block.segments[k].block_index for k in anc + [i])
                self.assertEqual(s.position, want)
                self.assertEqual(block.positions[s.start:s.start + s.length],
                                 list(range(s.position, s.position + s.length)))
            # siblings with different block indices start at different positions
            for a in block.segments:
                for b in block.segments:
                    if a is not b and a.parent == b.parent and a.block_index != b.block_index:
                        self.assertNotEqual(a.position, b.position)
        with self.assertRaises(ValueError):
            build_view(sd, sel, toy_tokenize, positions="flat")

    def test_scoped_tail(self):
        """A tail that sees only a scope: its mask, its positions, and the same visible keys and
        positions as a view of the scope alone (so the same answer)."""
        for scheme in ("tree", "block"):
            for seed in range(15):
                sd, tokens, rnd = random_dictionary(200 + seed)
                t = rnd.choice(tokens)
                sc = scope(sd, t) if rnd.random() < 0.5 else path(sd, t)
                header = [1, 2]
                full = build_view(sd, tokens, toy_tokenize, header=header, positions=scheme)
                tv = full.with_tail([7, 8, 9], sees=sc)
                seen = {i for i, s in enumerate(tv.segments) if s.token in set(sc)}
                for a in range(tv.tail_start, len(tv.input_ids)):
                    for b in range(len(tv.input_ids)):
                        sb = tv.segment_of[b]
                        want = b <= a and (sb in (HEADER, TAIL) or sb in seen)
                        self.assertEqual(tv.allowed(a, b), want)
                # the same as a view of the scope alone
                alone = build_view(sd, sc, toy_tokenize, header=header, positions=scheme).with_tail([7, 8, 9])

                def visible_keys(v):
                    return sorted((s.token, tuple(v.input_ids[s.start:s.start + s.length]),
                                   tuple(v.positions[s.start:s.start + s.length]))
                                  for i, s in enumerate(v.segments)
                                  if v.tail_sees is None or i in v.tail_sees)

                self.assertEqual(visible_keys(tv), visible_keys(alone))
                self.assertEqual(tv.positions[tv.tail_start:], alone.positions[alone.tail_start:])
        with self.assertRaises(KeyError):
            full.with_tail([1], sees=[10 ** 30 + 1])

    def test_ctg_coordinates_come_from_the_id(self):
        sd = StructuredDictionary()
        c = sd.open_context()
        a = sd.add(c, {1: "a"})
        b = sd.add(a, {1: "b"})
        x = sd.add(b, {1: "x"})
        before = build_view(sd, [c, a, b, x], toy_tokenize).segments[-1]
        sd.move(x, c)
        after = build_view(sd, [c, a, b, x], toy_tokenize).segments[-1]
        self.assertEqual((before.depth, after.depth), (3, 1))                 # current structure
        self.assertEqual((before.birth_depth, after.birth_depth), (3, 3))     # from the id
        self.assertEqual(before.block_index, after.block_index)
        self.assertEqual(after.block_index, block_index(x))

    def test_cache_signature_is_the_same_in_another_dictionary(self):
        """A segment's visible segments, their model tokens and positions—everything its keys and
        values depend on—are equal in a different dictionary where the same context was built
        among other contexts, and in a different selection containing its ancestors."""
        html = (DATA / "Test.3.html").read_text(encoding="utf-8")
        alone = parse_html(html, context=4)
        other = StructuredDictionary()
        parse_html((DATA / "Test.1.html").read_text(encoding="utf-8"), other, context=0)
        parse_html((DATA / "Test.4.html").read_text(encoding="utf-8"), other, context=2)
        merged = parse_html(html, other, context=4)
        self.assertEqual(alone.tokens(), merged.tokens())                     # equal ids

        header = toy_tokenize("you answer questions about the page")
        for scheme in ("tree", "block"):
            self._same_signatures(alone, merged, header, scheme)

    def _same_signatures(self, alone, merged, header, scheme):
        full = build_view(alone.sd, alone.tokens(), toy_tokenize, header=header, positions=scheme)
        for t in alone.tokens():
            part = build_view(merged.sd, scope(merged.sd, t), toy_tokenize, header=header, positions=scheme)

            def signature(view, token):
                i = next(k for k, s in enumerate(view.segments) if s.token == token)
                out = []
                for k in view.visible(i):
                    s = view.segments[k]
                    out.append((s.token, view.input_ids[s.start:s.start + s.length],
                                view.positions[s.start:s.start + s.length]))
                return out

            self.assertEqual(signature(full, t), signature(part, t))

    def test_selections(self):
        doc = parse_html((DATA / "Test.3.html").read_text(encoding="utf-8"))
        sd = doc.sd
        article = next(t for t in doc.tokens() if doc.tag(t) == "article")
        h1 = next(t for t in doc.tokens() if doc.tag(t) == "h1")
        self.assertEqual([doc.tag(t) for t in path(sd, h1)], ["root", "html", "body", "main", "article", "h1"])
        self.assertEqual([doc.tag(t) for t in scope(sd, article)],
                         ["root", "html", "body", "main", "article", "h1", "p", "p"])
        view = build_view(sd, scope(sd, article), toy_tokenize)
        p2 = view.segments[-1]
        self.assertEqual(view.segments[p2.parent].token, article)
        # the two paragraphs are siblings: same start position, they do not see each other
        p1 = view.segments[-2]
        self.assertEqual(p1.position, p2.position)
        self.assertNotIn(len(view.segments) - 2, view.visible(len(view.segments) - 1))


if __name__ == "__main__":
    unittest.main()
