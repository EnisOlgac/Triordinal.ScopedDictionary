"""ScopedDictionary: tokens with CTG identities, their structure kept by Triordinal DTree.

Tokens
------
A token is a node. Its handle is its *CTG id*, an odd integer fixed when the token is created: the
next active child of its parent in the CTG (``address.next_exponent``). The id is the token's
birth address and stays its name; ``address.parent_of(t)`` is the parent it was created under,
``address.address_of(t)`` its full address. Ids are never reused, not even after a deletion.

The current structure (parent, order, containment) is kept by a Triordinal DTree whose vertices
are named by the ids. The DTree's root is the CTG root 1; a *context* (a document, a session) is a
child of it, with the id 5, 85, 341, 5461, ... for the context numbers 0, 1, 2, 3, ... Contexts
with distinct numbers have disjoint ids in every instance, so they can be merged without renaming.

After a move (``move``) the current parent may differ from the birth parent; new children are
still allocated in the token's own block, so ids stay unique.

Pillars
-------
The even integers 2^e t (e >= 1) above a token t are its cells: what belongs to the token (text,
attributes, any data). ``cell(t, e)`` reads one, ``set_cell`` writes it; ``dictionary[n]`` reads
the cell with the integer n.

Definitions
-----------
``define(t, name, value)`` binds a name at a token; ``lookup(t, name)`` returns the binding of the
nearest token, from t up through its current ancestors, that defines the name (inherited lookup).
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Iterator, List, Optional

from triordinal.dtree import DTree

from triordinal.scoped_dictionary.address import (
    ROOT, cell as cell_integer, child_of, decode, is_active, next_exponent, parent_of,
)

_MISSING = object()
_FORMATS = ("triordinal.scoped_dictionary/1",
            "triordinal.structured_dictionary/1")    # 0.1.0 and 0.2.0, as StructuredDictionary


class _Token:
    __slots__ = ("node", "last", "cells", "defs")

    def __init__(self, node) -> None:
        self.node = node              # its DTree vertex
        self.last = 0                 # exponent of its last allocated child (0: none yet)
        self.cells: Dict[int, Any] = {}
        self.defs: Dict[str, Any] = {}


class ScopedDictionary:
    """Tokens with CTG ids, structured by a Triordinal DTree (see the module docstring)."""

    def __init__(self, positions: str = "rational") -> None:
        self._tree = DTree("ScopedDictionary", positions)
        self._tokens: Dict[int, _Token] = {}
        self._root: Optional[_Token] = None          # the CTG root 1, created with the first context
        self._root_last = 0                           # exponent of the last context allocated
        self._retired: Dict[int, int] = {}            # deleted context -> its last exponent

    # -- ids and tokens -----------------------------------------------------------------------
    def _tok(self, t: int) -> _Token:
        try:
            return self._tokens[t]
        except (KeyError, TypeError):
            raise KeyError(f"{t!r} is not a token of this dictionary") from None

    def __contains__(self, t) -> bool:
        return t in self._tokens

    def __len__(self) -> int:
        """Number of tokens, contexts included (the root 1 is not counted)."""
        return len(self._tokens)

    def _allocate(self, parent: int, tok: _Token) -> int:
        v = next_exponent(parent, tok.last)
        tok.last = v
        return child_of(parent, v)

    # -- contexts -----------------------------------------------------------------------------
    def open_context(self, number: Optional[int] = None) -> int:
        """Open a context and return its id: the next free one, or the one with the given context
        number (0 -> 5, 1 -> 85, 2 -> 341, ...). Equal numbers give equal ids in every instance."""
        if number is None:
            v = next_exponent(ROOT, self._root_last)
        else:
            if number < 0:
                raise ValueError("a context number is >= 0")
            v = next_exponent(ROOT, 0)
            for _ in range(number):
                v = next_exponent(ROOT, v)
        t = child_of(ROOT, v)
        if t in self._tokens:
            raise ValueError(f"context {t} is already open")
        if self._root is None:
            node = self._tree.insert(str(ROOT), str(t))
            self._root = _Token(self._tree.get_node(str(ROOT)))
        else:
            node = self._tree.insert(self._root.node, str(t))
        self._root_last = max(self._root_last, v)
        tok = _Token(node)
        tok.last = self._retired.pop(t, 0)          # a reopened context does not reuse old ids
        self._tokens[t] = tok
        return t

    @property
    def contexts(self) -> List[int]:
        """The open contexts, in order."""
        return [] if self._root is None else [int(c.name) for c in self._root.node.children]

    # -- adding tokens ------------------------------------------------------------------------
    def add(self, parent: int, cells: Optional[Dict[int, Any]] = None) -> int:
        """Add a token as the last child of ``parent``; returns its id."""
        p = self._tok(parent)
        t = self._allocate(parent, p)
        tok = _Token(self._tree.insert(p.node, str(t)))
        self._tokens[t] = tok
        if cells:
            for e, value in cells.items():
                self.set_cell(t, e, value)
        return t

    def add_after(self, sibling: int, cells: Optional[Dict[int, Any]] = None) -> int:
        """Add a token directly after ``sibling`` (after its subtree), under the same parent."""
        s = self._tok(sibling)
        if s.node.parent is None or s.node.parent is self._root_node:
            raise ValueError("use open_context for contexts")
        parent = int(s.node.parent.name)
        t = self._allocate(parent, self._tokens[parent])
        self._tokens[t] = _Token(self._tree.insert_after(s.node, str(t)))
        if cells:
            for e, value in cells.items():
                self.set_cell(t, e, value)
        return t

    def add_before(self, sibling: int, cells: Optional[Dict[int, Any]] = None) -> int:
        """Add a token directly before ``sibling``, under the same parent."""
        s = self._tok(sibling)
        if s.node.parent is None or s.node.parent is self._root_node:
            raise ValueError("use open_context for contexts")
        parent = int(s.node.parent.name)
        t = self._allocate(parent, self._tokens[parent])
        self._tokens[t] = _Token(self._tree.insert_before(s.node, str(t)))
        if cells:
            for e, value in cells.items():
                self.set_cell(t, e, value)
        return t

    @property
    def _root_node(self):
        return None if self._root is None else self._root.node

    # -- pillar cells -------------------------------------------------------------------------
    def set_cell(self, t: int, e: int, value: Any) -> int:
        """Store ``value`` in cell e >= 1 of token t; returns the cell's integer 2^e t."""
        tok = self._tok(t)
        n = cell_integer(t, e)
        tok.cells[e] = value
        return n

    def cell(self, t: int, e: int, default: Any = None) -> Any:
        return self._tok(t).cells.get(e, default)

    def cells(self, t: int) -> Dict[int, Any]:
        """The cells of token t: {cell integer 2^e t: value}, by e."""
        return {cell_integer(t, e): v for e, v in sorted(self._tok(t).cells.items())}

    def __getitem__(self, n: int) -> Any:
        """The value of the cell with the integer n (even)."""
        t, e = decode(n)
        if e == 0:
            raise KeyError(f"{n} is a token, not a cell; use cell(t, e)")
        value = self._tok(t).cells.get(e, _MISSING)
        if value is _MISSING:
            raise KeyError(n)
        return value

    # -- definitions and inherited lookup ------------------------------------------------------
    def define(self, t: int, name: str, value: Any) -> None:
        self._tok(t).defs[name] = value

    def undefine(self, t: int, name: str) -> None:
        del self._tok(t).defs[name]

    def lookup(self, t: int, name: str, default: Any = _MISSING) -> Any:
        """The value of ``name`` at the nearest token, from t up through its current ancestors,
        that defines it."""
        node = self._tok(t).node
        while node is not None and node is not self._root_node:
            tok = self._tokens[int(node.name)]
            value = tok.defs.get(name, _MISSING)
            if value is not _MISSING:
                return value
            node = node.parent
        if default is _MISSING:
            raise KeyError(name)
        return default

    def defined_at(self, t: int, name: str) -> Optional[int]:
        """The token whose definition of ``name`` ``lookup(t, name)`` returns, or None."""
        node = self._tok(t).node
        while node is not None and node is not self._root_node:
            if name in self._tokens[int(node.name)].defs:
                return int(node.name)
            node = node.parent
        return None

    # -- structure ------------------------------------------------------------------------------
    def parent(self, t: int) -> Optional[int]:
        """The current parent; None for a context."""
        up = self._tok(t).node.parent
        return None if up is None or up is self._root_node else int(up.name)

    def birth_parent(self, t: int) -> Optional[int]:
        """The parent t was created under (from the id alone); None for a context."""
        self._tok(t)
        p = parent_of(t)
        return None if p == ROOT else p

    def children(self, t: int) -> List[int]:
        return [int(c.name) for c in self._tok(t).node.children]

    def context_of(self, t: int) -> int:
        node = self._tok(t).node
        while node.parent is not self._root_node:
            node = node.parent
        return int(node.name)

    def depth(self, t: int) -> int:
        """Depth below its context (a context has depth 0)."""
        return self._tree.depth(self._tok(t).node) - 1

    def is_ancestor(self, u: int, v: int) -> bool:
        """u is a proper ancestor of v in the current structure."""
        return self._tree.can_reach(self._tok(u).node, self._tok(v).node)

    def common_ancestor(self, tokens: Iterable[int]) -> Optional[int]:
        """The deepest common ancestor-or-self of the tokens; None if they lie in different
        contexts. Sort by Q1, then climb from the first until its block holds the last."""
        nodes = [self._tok(t).node for t in tokens]
        if not nodes:
            raise ValueError("common_ancestor needs at least one token")
        members = self._tree.vmin(nodes).members         # in Q1 order
        first, last = self._tree.get_node(members[0]), self._tree.get_node(members[-1])
        u = first
        while u is not last and not self._tree.can_reach(u, last):
            u = u.parent
        return None if u is self._root_node else int(u.name)

    def subtree(self, t: int) -> List[int]:
        """t and its descendants, in reading order (Q1)."""
        return [int(n) for n in self._tree.subtree(self._tok(t).node)]

    def reading_order(self, t: Optional[int] = None) -> List[int]:
        """All tokens in reading order (Q1), or those of t's subtree."""
        if t is not None:
            return self.subtree(t)
        return [int(n) for n in self._tree.q1 if n != str(ROOT)]

    # -- changes ----------------------------------------------------------------------------------
    def move(self, t: int, new_parent: int) -> None:
        """Move t with its subtree under ``new_parent``, as its last child. Ids do not change."""
        tok, p = self._tok(t), self._tok(new_parent)
        if tok.node.parent is self._root_node:
            raise ValueError("a context cannot be moved")
        if t == new_parent or self._tree.can_reach(tok.node, p.node):
            raise ValueError("new_parent lies inside the subtree being moved")
        self._tree.cut_n_paste(tok.node, p.node)

    def delete(self, t: int) -> List[int]:
        """Remove t and its subtree; returns the removed ids in reading order. Ids are not
        reused."""
        tok = self._tok(t)
        if tok.node.parent is self._root_node:
            self._retired[t] = tok.last
        names = self._tree.delete_subtree(tok.node)
        removed = [int(n) for n in names]
        for r in removed:
            del self._tokens[r]
        return removed

    # -- portable form ----------------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        """A JSON-ready form. Ids are written as decimal strings (they can exceed 64 bits)."""
        out = {"format": "triordinal.scoped_dictionary/1", "root_last": self._root_last,
               "retired": {str(t): last for t, last in self._retired.items()}, "tokens": []}
        for t in self.reading_order():
            tok = self._tokens[t]
            out["tokens"].append({
                "id": str(t),
                "parent": None if self.parent(t) is None else str(self.parent(t)),
                "last": tok.last,
                "cells": {str(e): v for e, v in sorted(tok.cells.items())},
                "defs": dict(tok.defs),
            })
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any], positions: str = "rational") -> "ScopedDictionary":
        if data.get("format") not in _FORMATS:
            raise ValueError("not a scoped dictionary")
        sd = cls(positions)
        for rec in data["tokens"]:                       # reading order: parents come first
            t = int(rec["id"])
            if rec["parent"] is None:
                if parent_of(t) != ROOT or not is_active(t):
                    raise ValueError(f"{t} is not a context id")
                if sd._root is None:
                    node = sd._tree.insert(str(ROOT), str(t))
                    sd._root = _Token(sd._tree.get_node(str(ROOT)))
                else:
                    node = sd._tree.insert(sd._root.node, str(t))
            else:
                node = sd._tree.insert(sd._tok(int(rec["parent"])).node, str(t))
            tok = _Token(node)
            tok.last = rec["last"]
            tok.cells = {int(e): v for e, v in rec["cells"].items()}
            tok.defs = dict(rec["defs"])
            sd._tokens[t] = tok
        sd._root_last = data["root_last"]
        sd._retired = {int(t): last for t, last in data.get("retired", {}).items()}
        return sd

    def __iter__(self) -> Iterator[int]:
        return iter(self.reading_order())

    def __repr__(self) -> str:
        return f"ScopedDictionary({len(self)} tokens, contexts {self.contexts})"
