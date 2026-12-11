# Changelog

## 1.0.2 (December 11, 2026)
Documentation only; the code is unchanged from 1.0.0.
- The package README (the PyPI page) says what the package is good for, with the results of the
  experiments and a link to them: focus, questions asked structurally, work done once, rules and
  "none" decided by the structure, answers with their derivation.
- The repository's showcases now include runs 10 (widening the scope) and 11 (filling the blanks of
  a template), described in showcases/EXPERIMENTS.md; they are not part of the packages.

## 1.0.1 (December 11, 2026)
Documentation only; the code is unchanged from 1.0.0.
- A description of what ScopedDictionary is good for: the README's opening, "What it is good for" and
  "How it works, in short"; the one-line description on PyPI and NuGet; the title and abstract in
  CITATION.cff (used by Zenodo).
- README and CITATION.cff: the Zenodo DOI (all versions) 10.5281/zenodo.25073599.

## 1.0.0 (December 10, 2026)
First stable release. From 1.0.0 the public API below follows semantic versioning: it changes
incompatibly only with a new major version.

Public API (Python; C# the same in PascalCase unless noted):
- `ScopedDictionary`: contexts (`open_context`, `contexts`), tokens (`add`, `add_after`,
  `add_before`, `move`, `delete`), pillar cells (`set_cell`, `cell`, `cells`, `sd[n]`),
  definitions (`define`, `undefine`, `lookup`, `defined_at`; C# also `TryLookup`), structure
  (`parent`, `birth_parent`, `children`, `context_of`, `depth`, `is_ancestor`, `common_ancestor`,
  `subtree`, `reading_order`), portable form (`to_dict`, `from_dict`; Python only).
- The address layer (`address_of`, `parent_of`, `exponent_of`, `child_of`, `first_exponent`,
  `next_exponent`, `children_exponents`, `block_index`, `is_active`, `depth`, `value`, `roots`,
  `cell`, `decode`; C# `Ctg` and `Address`).
- The model interface (`build_view`, `ModelView`, `Segment`, `scope`, `path`; C# `Model`,
  `ModelView`, `Segment`, `PositionScheme`).
- The HTML front end (`parse_html`, `HTMLDocument`, `normalize_text`, `TEXT_CELL`,
  `FIRST_ATTRIBUTE_CELL`; C# `HtmlFrontEnd.Parse`, `HtmlDocument`).

Changes since 0.2.0:
- Narrower API: the HTML tokenizer and the parser's tag tables are internal (C# `HtmlTokenizer`,
  `HtmlEvent`, `HtmlEventKind`, `HtmlFrontEnd.VoidElements`, `InlineTags`, `ClosesOnOpen`;
  Python `_VOID_ELEMENTS`, `_INLINE_TAGS`, `_CLOSES_ON_OPEN`).
- `from_dict` reads the portable form written by 0.1.0 and 0.2.0 (format
  `triordinal.structured_dictionary/1`) as well as the new `triordinal.scoped_dictionary/1`.
- Solution file lists the library and the test project; CI builds and tests C# and Python
  (3.10, 3.12, 3.13) and runs the showcase scripts without a model; releases publish to PyPI and
  NuGet by Trusted Publishing.
- README: an extended description of the package; showcases/ with the experiments (runs 1–9),
  their scripts and data (part of the repository, not of the packages).
- Renamed from StructuredDictionary to ScopedDictionary: repository Triordinal.ScopedDictionary,
  PyPI `triordinal-scoped-dictionary` (import `triordinal.scoped_dictionary`), NuGet
  `Triordinal.ScopedDictionary`, class `ScopedDictionary` (Python and C#). The entries below use the
  new names; versions 0.1.0 and 0.2.0 were named StructuredDictionary.
- Model interface: a scoped tail, `with_tail(ids, sees=...)` (C# `WithTail(ids, sees)`): the
  question sees only the header, the named segments (e.g. `path` or `scope` of a token) and
  itself; its positions continue after the furthest of them, so the answer is the same as with a
  view of those segments alone (tested in both languages, for both position schemes).
- Model interface: a second position scheme, `positions="block"` (C# `PositionScheme.Block`) with
  `gap`: as the tree scheme, plus gap times the segment's block index j from its id, so siblings
  start apart; like the tree scheme it depends only on the ancestry and the segment's own id, so
  caches stay reusable (tested). The tree scheme stays the default and identical to structctx.
- Model interface (Python `model.build_view`, C# `Model.BuildView`): a selection of tokens as the
  input of a language model—model token ids (any tokenizer; optional header and tail), the
  attention rule (causal; a segment sees the header, its selected ancestors and itself),
  tree positions (a segment starts after its nearest selected ancestor's span), and per segment
  its id as cache key, its depth, and the CTG coordinates from the id (birth depth, block index).
  Selections `scope` and `path`. Plain lists, no numpy or torch.
- Identical to structctx: on all 13 structctx data sets the token sequence, mask and positions
  equal structctx's tree_mask and tree_positions (tools/check_structctx.py).
- Cache property tested: a token's visible segments, model tokens and positions are the same in
  another dictionary where its context was built among other contexts, and in another selection.
- Address layer: `block_index` (C# `Ctg.BlockIndex`), the paper's j.
- HTML front end (Python `parse_html`, C# `HtmlFrontEnd.Parse`): a document becomes a context of a ScopedDictionary,
  a port of Enis Olgac's Structured.Dictionary parser—structural tags become tokens, inline tags
  stay in the text, void tags are tokens without children, implicit closing as in the original;
  text in cell 1 (2t), attributes as "name/value" in cells 2, 3, … (4t, 8t, …); tags and an
  attribute index (find_by_id, find_by_class, find_by_attr, find_by_attr_key).
- C#: `HtmlTokenizer`, a small tokenizer giving the same events as Python's html.parser for a
  complete document (checked, as a Python model with the same loops, against html.parser on the
  samples and 20,000 generated documents); character references by WebUtility.HtmlDecode.
- Tests (both languages): for four sample documents the same ids, tree, cells and index as the
  original parser (python/scoped_dictionary/tests/data/golden.json, written by make_golden.py
  from the original).

## 0.2.0
- ScopedDictionary (Python and C#): contexts (5, 85, 341, … by context number, equal in every
  instance), tokens with CTG ids allocated in their parent's block (never reused, also after
  deletions and after reopening a context), pillar cells (2^e·t), definitions with inherited
  lookup, structure by Triordinal DTree (parent, children, depth, ancestor test, common ancestor
  of any number of tokens, subtree, reading order), moves (ids keep their birth), deletion,
  portable form (Python: to_dict/from_dict).
- Tests against a brute-force model of the same operations (Python and C#).

## 0.1.0
- The CTG address layer (Python and C#): parent and exponent by shifts and adds, children with
  inactive leaves skipped, nested addresses, context roots, pillar cells.
