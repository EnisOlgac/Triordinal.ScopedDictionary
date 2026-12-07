"""HTML front end: an HTML document as a context of a StructuredDictionary.

A port of Enis Olgac's Structured.Dictionary parser (ctg_parser.py) onto StructuredDictionary;
for the same document it gives the same ids, the same tree and the same cell contents.

- Structural tags (html, body, div, p, ...) become tokens, as the last child of the open element.
- Inline tags (b, em, a, span, ...) create no token; they stay, as written, in the text of the
  enclosing element.
- Void tags (img, br, ...) become tokens without children.
- Elements whose end tag HTML allows to be omitted (li, p, td, ...) are closed when a tag opens
  that ends them.
- Text is normalized (lower case, white space collapsed) and kept in cell 1 of its element (the
  integer 2t); the attributes, as "name/value", in cells 2, 3, ... (4t, 8t, ...) in their order.
- The tag of a token is kept in ``HTMLDocument.tags``; an index of attribute values serves
  ``find_by_id``, ``find_by_class``, ``find_by_attr`` and ``find_by_attr_key``.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from typing import Dict, List, Optional, Tuple

from triordinal.structured_dictionary.dictionary import StructuredDictionary

VOID_ELEMENTS = {
    "area", "base", "br", "col", "embed", "hr", "img", "input",
    "link", "meta", "param", "source", "track", "wbr",
}

INLINE_TAGS = {
    "strong", "b", "em", "i", "code", "kbd", "samp", "var",
    "s", "del", "strike", "ins", "u", "sup", "sub",
    "small", "mark", "cite", "q", "abbr", "span", "a",
    "time", "data", "dfn", "bdi", "bdo", "ruby", "rt", "rp",
}

# opening tag Y closes the open elements X at the top of the stack: Y -> {X, ...}
CLOSES_ON_OPEN = {
    "li": {"li"},
    "dt": {"dt", "dd"},
    "dd": {"dt", "dd"},
    "p": {"p"},
    "tr": {"tr", "th", "td"},
    "td": {"td", "th"},
    "th": {"td", "th"},
    "thead": {"thead", "tbody", "tfoot"},
    "tbody": {"thead", "tbody", "tfoot"},
    "tfoot": {"thead", "tbody", "tfoot"},
    "option": {"option"},
    "optgroup": {"optgroup", "option"},
    "head": {"head"},
    "body": {"head"},
}

TEXT_CELL = 1
FIRST_ATTRIBUTE_CELL = 2


def normalize_text(text: str) -> str:
    """Lower case, white space collapsed."""
    return re.sub(r"\s+", " ", text.lower())


class HTMLDocument:
    """A parsed document: its context in a StructuredDictionary and its tags and attribute index."""

    def __init__(self, sd: StructuredDictionary, root: int) -> None:
        self.sd = sd
        self.root = root
        self.tags: Dict[int, str] = {root: "root"}
        self.xref: Dict[Tuple[str, str], List[int]] = {}

    # -- content ----------------------------------------------------------------------------------
    def tag(self, t: int) -> str:
        return self.tags[t]

    def text(self, t: int) -> Optional[str]:
        return self.sd.cell(t, TEXT_CELL)

    def attributes(self, t: int) -> List[str]:
        """The attributes of t as "name/value", in their order."""
        out, e = [], FIRST_ATTRIBUTE_CELL
        while True:
            v = self.sd.cell(t, e)
            if v is None:
                return out
            out.append(v)
            e += 1

    def tokens(self) -> List[int]:
        """The document's tokens in reading order, the root first."""
        return self.sd.subtree(self.root)

    # -- cross-reference -----------------------------------------------------------------------------
    def find_by_attr(self, key: str, value: str) -> List[int]:
        return list(self.xref.get((key, value), []))

    def find_by_attr_key(self, key: str) -> List[int]:
        out: List[int] = []
        for (k, _), ts in self.xref.items():
            if k == key:
                out.extend(ts)
        return out

    def find_by_id(self, value: str) -> Optional[int]:
        ts = self.xref.get(("id", value))
        return ts[0] if ts else None

    def find_by_class(self, value: str) -> List[int]:
        return self.find_by_attr("class", value)


class _Parser(HTMLParser):
    def __init__(self, doc: HTMLDocument) -> None:
        super().__init__(convert_charrefs=True)
        self.doc = doc
        self.stack: List[Tuple[int, str]] = [(doc.root, "root")]
        self.text: Dict[int, List[str]] = {}

    def _current(self) -> int:
        return self.stack[-1][0]

    def _append(self, s: str) -> None:
        self.text.setdefault(self._current(), []).append(s)

    def _close_implicit(self, tag: str) -> None:
        closeable = CLOSES_ON_OPEN.get(tag)
        if closeable:
            while len(self.stack) > 1 and self.stack[-1][1] in closeable:
                self.stack.pop()

    def _new(self, tag: str, attrs) -> int:
        t = self.doc.sd.add(self._current())
        self.doc.tags[t] = tag
        e = FIRST_ATTRIBUTE_CELL
        for name, value in attrs:
            value = "" if value is None else value
            self.doc.sd.set_cell(t, e, f"{name}/{value}")
            self.doc.xref.setdefault((name, value), []).append(t)
            e += 1
        return t

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag in INLINE_TAGS:
            self._append(f"<{tag}>")
            return
        if tag in VOID_ELEMENTS:
            self._new(tag, attrs)
            return
        self._close_implicit(tag)
        t = self._new(tag, attrs)
        self.stack.append((t, tag))

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in INLINE_TAGS:
            self._append(f"</{tag}>")
            return
        if tag in VOID_ELEMENTS:
            return
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i][1] == tag:
                del self.stack[i:]
                break

    def handle_data(self, data):
        s = normalize_text(data)
        if s:
            self._append(s)


def parse_html(html: str, sd: Optional[StructuredDictionary] = None,
               context: Optional[int] = None) -> HTMLDocument:
    """Parse ``html`` into a new context of ``sd`` (a new dictionary if None); ``context`` is the
    context number (None: the next free one)."""
    sd = StructuredDictionary() if sd is None else sd
    doc = HTMLDocument(sd, sd.open_context(context))
    p = _Parser(doc)
    p.feed(html)
    p.close()
    for t, parts in p.text.items():
        s = "".join(parts).strip()
        if s:
            sd.set_cell(t, TEXT_CELL, s)
    return doc
