# Triordinal.StructuredDictionary

StructuredDictionary gives every token of a context an identity in the Canonical Triple-Graph
(CTG) and keeps the structure of the context in [Triordinal DTree](https://github.com/EnisOlgac/Triordinal).

- **Identity.** A token is a node with a CTG address: the nested pair (parent address, exponent),
  its integer (2^v m − 1)/3 computed on demand. The address is fixed a priori and the same in every
  instance; separate contexts are separate children of the CTG root (5, 85, 341, 5461, …), so
  contexts built apart can be merged without renaming. A token keeps its birth address when the
  structure moves it.
- **Pillars.** The even integers 2^e·v above a token v hold what belongs to it (text, attributes,
  other data); an integer t decodes as v = t >> tzcnt(t), e = tzcnt(t).
- **Structure.** Containment, reading order, moves and common ancestors come from Triordinal DTree.

Status: pre-release. Version 0.1.0 contains the address layer (Python; C# in progress).

## Packages

| | Python (PyPI, import) | NuGet (namespace) | Depends on |
|---|---|---|---|
| StructuredDictionary | triordinal-structured-dictionary (triordinal.structured_dictionary) | Triordinal.StructuredDictionary (Triordinal.StructuredDictionary) | Triordinal DTree, DList |

## Tests

```
cd python/structured_dictionary
python -m unittest discover -s tests -v
```

## Reference

E. Olgac, *The Canonical Triple-Graph: A Structural Organization of the Positive Integers*,
preprint, Zenodo, 2026, https://doi.org/10.5281/zenodo.17909390.

## License

StructuredDictionary is dual-licensed:

- under the [GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0), or
- under a commercial license for use outside the terms of the AGPL, for example in closed-source
  products or services; see [COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md).

Triordinal DList and DTree, on which it depends, are MIT-licensed.
