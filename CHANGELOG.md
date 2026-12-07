# Changelog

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
