# triordinal-structured-dictionary

StructuredDictionary (part of Triordinal): CTG addresses as the identities of tokens, the
structure kept by [Triordinal DTree](https://github.com/EnisOlgac/Triordinal).

Pre-release 0.2.0: the address layer and the dictionary.

```python
from triordinal.structured_dictionary import ROOT, child_of, next_exponent, parent_of, roots, value

doc = next(roots())                  # (1, 4), value 5: the root of a separate context
v = next_exponent(5)                 # first active child of 5
child_of(5, v)                       # 13
parent_of(13)                        # 5: (3n + 1) >> tzcnt(3n + 1)

from triordinal.structured_dictionary import StructuredDictionary

sd = StructuredDictionary()
doc = sd.open_context()              # 5
t = sd.add(doc, {1: "text"})         # 13, text in cell 1 (the integer 26)
sd.define(doc, "lang", "en")
sd.lookup(t, "lang")                 # "en"

from triordinal.structured_dictionary.html import parse_html

doc = parse_html('<html><body><div id="main"><p>Hello <b>world</b></p></div></body></html>')
main = doc.find_by_id("main")        # 11
doc.text(doc.sd.children(main)[0])   # "hello <b>world</b>"

from triordinal.structured_dictionary.model import build_view, scope

view = build_view(doc.sd, scope(doc.sd, main), tokenize)   # tokenize: text -> list of ids
view.input_ids, view.positions       # for the model
view.allowed(a, b)                   # may model token a attend to model token b
view.cache_keys                      # the ids of the segments
```

License: AGPL-3.0, or a commercial license from the author (see the repository).
