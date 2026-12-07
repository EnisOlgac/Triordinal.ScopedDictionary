"""Model interface: tokens of a StructuredDictionary as the input of a language model.

A selection of dictionary tokens becomes a *view*: each dictionary token is a *segment*, whose text
is split into model tokens by any tokenizer (a function text -> list of ids). The view gives
what a transformer needs to see the structure, as plain lists (no dependency on numpy or torch):

- ``input_ids``: an optional header, then the segments in reading order (Q1), then an optional
  tail (a question, an answer).
- the attention rule, as in structctx's tree mask: causal, and a segment's model tokens see the
  header and the model tokens of the segment's selected ancestors and of itself; the header sees
  everything before it, and so does the tail—unless it is scoped (``with_tail(ids, sees=...)``):
  then it sees only the header, the named segments and itself, and the answer is the same as with
  a view of those segments alone. ``visible(i)`` lists the segments that segment i sees,
  ``allowed(a, b)`` answers for two model tokens, ``token_mask()`` gives the full matrix.
- ``positions``, by one of two schemes; both depend on a segment's ancestry and its own id alone:
  - ``"tree"`` (default), as structctx's tree_positions: a segment starts right after the span of
    its nearest selected ancestor (after the header for a top segment), so siblings share a start;
  - ``"block"``: as "tree", plus ``gap`` times the segment's block index j (from its id), so
    siblings start at different positions—without depending on the other siblings.
  The tail continues after the furthest segment.
- per segment, the dictionary id (``cache_key``), its depth among the selected segments, and the
  CTG's own coordinates, from the id alone: ``birth_depth`` and ``block_index`` (the paper's j).

Why ancestry alone matters: under this mask a segment's keys and values depend only on the
header, its ancestors and itself, and with tree positions so do its positions. So the cached keys
and values of a segment, stored under its id, are valid in every view with the same header and
the same ancestors—also in a view of another dictionary in which the same context was built, or
into which it was merged (context numbers give equal ids everywhere).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, List, Optional, Sequence

from triordinal.structured_dictionary.address import address_of, block_index, depth as address_depth
from triordinal.structured_dictionary.dictionary import StructuredDictionary

Tokenize = Callable[[str], List[int]]

HEADER = -1        # segment_of for header tokens
TAIL = -2          # segment_of for tail tokens


@dataclass
class Segment:
    token: int                 # the dictionary id (its cache key)
    parent: Optional[int]      # index of the nearest selected ancestor segment, None at the top
    start: int                 # index of its first model token in input_ids
    length: int                # number of model tokens
    position: int              # tree position of its first model token
    depth: int                 # number of selected ancestors
    birth_depth: int           # depth of its CTG address below its context (from the id)
    block_index: int           # its index j in its birth parent's block (from the id)

    @property
    def cache_key(self) -> int:
        return self.token


@dataclass
class ModelView:
    input_ids: List[int]
    positions: List[int]
    segment_of: List[int]                  # per model token: segment index, HEADER or TAIL
    segments: List[Segment]
    header_length: int
    tail_start: int                        # len(input_ids) when there is no tail
    _ancestors: List[frozenset] = field(repr=False, default_factory=list)
    tail_sees: Optional[frozenset] = None  # segment indices the tail sees (None: all)

    # -- attention ----------------------------------------------------------------------------
    def visible(self, i: int) -> List[int]:
        """The segments that segment i sees: its selected ancestors and itself, top first."""
        out, k = [], i
        while k is not None:
            out.append(k)
            k = self.segments[k].parent
        return out[::-1]

    def allowed(self, a: int, b: int) -> bool:
        """May model token a attend to model token b?"""
        if b > a:
            return False
        sa, sb = self.segment_of[a], self.segment_of[b]
        if sb == HEADER:
            return True
        if sa == TAIL:
            return sb == TAIL or self.tail_sees is None or sb in self.tail_sees
        if sa == HEADER:
            return True
        if sb == TAIL:
            return False
        return sb == sa or sb in self._ancestors[sa]

    def token_mask(self) -> List[List[bool]]:
        """allowed[a][b] for all model tokens (L x L). For long inputs prefer ``visible``."""
        L = len(self.input_ids)
        return [[self.allowed(a, b) for b in range(L)] for a in range(L)]

    # -- tail ---------------------------------------------------------------------------------
    def with_tail(self, ids: Sequence[int], sees: Optional[Iterable[int]] = None) -> "ModelView":
        """A copy with ``ids`` appended as the tail (replacing any tail). Without ``sees`` the tail
        sees everything before it; with ``sees`` (dictionary ids of segments of this view) only the
        header, those segments and itself. Its positions continue after the furthest segment it
        sees, so a scoped tail gets the same answer as a view of its segments alone."""
        a = self.tail_start
        scoped = None
        if sees is not None:
            index = {s.token: i for i, s in enumerate(self.segments)}
            try:
                scoped = frozenset(index[t] for t in sees)
            except KeyError as e:
                raise KeyError(f"{e.args[0]!r} is not a segment of this view") from None
        seen = self.segments if scoped is None else [self.segments[i] for i in scoped]
        end = max([self.header_length] + [s.position + s.length for s in seen])
        return ModelView(
            input_ids=self.input_ids[:a] + list(ids),
            positions=self.positions[:a] + list(range(end, end + len(ids))),
            segment_of=self.segment_of[:a] + [TAIL] * len(ids),
            segments=self.segments,
            header_length=self.header_length,
            tail_start=a,
            _ancestors=self._ancestors,
            tail_sees=scoped,
        )

    @property
    def cache_keys(self) -> List[int]:
        return [s.token for s in self.segments]


def _text_of(sd: StructuredDictionary) -> Callable[[int], str]:
    def text(t: int) -> str:
        v = sd.cell(t, 1)
        return "" if v is None else str(v)
    return text


POSITION_SCHEMES = ("tree", "block")


def build_view(sd: StructuredDictionary, tokens: Iterable[int], tokenize: Tokenize,
               header: Sequence[int] = (), text: Optional[Callable[[int], str]] = None,
               separator: str = "", positions: str = "tree", gap: int = 64) -> ModelView:
    """The view of the selected ``tokens`` (any order; duplicates ignored). The text of a token
    is ``text(t)`` (default: its cell 1), followed by ``separator``, tokenized by ``tokenize``.
    ``positions``: "tree" or "block" (with ``gap``), see the module docstring."""
    if positions not in POSITION_SCHEMES:
        raise ValueError(f"positions must be one of {POSITION_SCHEMES}")
    if gap < 0:
        raise ValueError("gap must be >= 0")
    text = _text_of(sd) if text is None else text
    selected = list(dict.fromkeys(tokens))
    for t in selected:
        if t not in sd:
            raise KeyError(f"{t!r} is not a token of this dictionary")
    chosen = set(selected)
    order = [t for t in sd.reading_order() if t in chosen] if chosen else []

    ids: List[int] = list(header)
    segment_of: List[int] = [HEADER] * len(ids)
    pos_list: List[int] = list(range(len(ids)))
    segments: List[Segment] = []
    ancestors: List[frozenset] = []
    stack: List[int] = []                                # segment indices of the open ancestors
    for t in order:
        while stack and not sd.is_ancestor(segments[stack[-1]].token, t):
            stack.pop()
        parent = stack[-1] if stack else None
        toks = list(tokenize(text(t) + separator))
        j = block_index(t)
        pos = len(header) if parent is None else segments[parent].position + segments[parent].length
        if positions == "block":
            pos += gap * j
        i = len(segments)
        segments.append(Segment(
            token=t, parent=parent, start=len(ids), length=len(toks), position=pos,
            depth=len(stack), birth_depth=address_depth(address_of(t)) - 1, block_index=j,
        ))
        ancestors.append(frozenset(stack))
        ids += toks
        segment_of += [i] * len(toks)
        pos_list += list(range(pos, pos + len(toks)))
        stack.append(i)
    return ModelView(ids, pos_list, segment_of, segments, len(header), len(ids), ancestors)


# -- selections ------------------------------------------------------------------------------------

def scope(sd: StructuredDictionary, t: int) -> List[int]:
    """t's ancestors within its context and t's subtree, in reading order (structctx's
    scope_set): what a question about t needs."""
    up, p = [], sd.parent(t)
    while p is not None:
        up.append(p)
        p = sd.parent(p)
    return up[::-1] + sd.subtree(t)


def path(sd: StructuredDictionary, t: int) -> List[int]:
    """t and its ancestors within its context, top first."""
    out = [t]
    p = sd.parent(t)
    while p is not None:
        out.append(p)
        p = sd.parent(p)
    return out[::-1]
