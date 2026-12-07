# Changelog

## Unreleased
- HTML front end (Python `parse_html`, C# `HtmlFrontEnd.Parse`): a document becomes a context of a StructuredDictionary,
  a port of Enis Olgac's Structured.Dictionary parser—structural tags become tokens, inline tags
  stay in the text, void tags are tokens without children, implicit closing as in the original;
  text in cell 1 (2t), attributes as "name/value" in cells 2, 3, … (4t, 8t, …); tags and an
  attribute index (find_by_id, find_by_class, find_by_attr, find_by_attr_key).
- C#: `HtmlTokenizer`, a small tokenizer giving the same events as Python's html.parser for a
  complete document (checked, as a Python model with the same loops, against html.parser on the
  samples and 20,000 generated documents); character references by WebUtility.HtmlDecode.
- Tests (both languages): for four sample documents the same ids, tree, cells and index as the
  original parser (python/structured_dictionary/tests/data/golden.json, written by make_golden.py
  from the original).

## 0.2.0
- StructuredDictionary (Python and C#): contexts (5, 85, 341, … by context number, equal in every
  instance), tokens with CTG ids allocated in their parent's block (never reused, also after
  deletions and after reopening a context), pillar cells (2^e·t), definitions with inherited
  lookup, structure by Triordinal DTree (parent, children, depth, ancestor test, common ancestor
  of any number of tokens, subtree, reading order), moves (ids keep their birth), deletion,
  portable form (Python: to_dict/from_dict).
- Tests against a brute-force model of the same operations (Python and C#).

## 0.1.0
- The CTG address layer (Python and C#): parent and exponent by shifts and adds, children with
  inactive leaves skipped, nested addresses, context roots, pillar cells.
