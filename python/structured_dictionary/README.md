# triordinal-structured-dictionary

StructuredDictionary (part of Triordinal): CTG addresses as the identities of tokens, the
structure kept by [Triordinal DTree](https://github.com/EnisOlgac/Triordinal).

Pre-release 0.1.0: the address layer only.

```python
from triordinal.structured_dictionary import ROOT, child_of, next_exponent, parent_of, roots, value

doc = next(roots())                  # (1, 4), value 5: the root of a separate context
v = next_exponent(5)                 # first active child of 5
child_of(5, v)                       # 13
parent_of(13)                        # 5: (3n + 1) >> tzcnt(3n + 1)
```

License: AGPL-3.0, or a commercial license from the author (see the repository).
