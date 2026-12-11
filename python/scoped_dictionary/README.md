# triordinal-scoped-dictionary

Structured context for language models: give every piece of a document a permanent name, let settings flow down the structure, and show a model only what a question needs.

ScopedDictionary keeps structured context in order: the sections of a document, the notes of a register, the elements of a web page. Every piece gets a permanent name, the same wherever it appears, and the dictionary keeps what contains what. Whatever is defined at a group (an owner, a setting, an access class) applies to everything below it, until a lower group says otherwise, just as names do in the nested scopes of a program.

For a language model, it builds exactly the view a question needs: only the relevant pieces, in order, with their context. The model's work on a piece is computed once and reused wherever that piece appears. The structure is kept by [Triordinal DTree](https://github.com/EnisOlgac/Triordinal), the names are ids in the Canonical Triple-Graph.

## What it is good for

What a small model (Qwen2.5-0.5B, used as it is, on synthetic registers) did with the views this package builds, in the [experiments](https://github.com/EnisOlgac/Triordinal.ScopedDictionary/blob/main/showcases/EXPERIMENTS.md):

- **Focus.** Shown only the path that answers a question, the model chose the right answer in 0.90 of 90 questions; shown its register as flat text, in 0.36, and all four registers, in 0.24 (chance 0.25).
- **Questions asked structurally.** With each question cut at the nearest definition, and questions across several branches split into one per branch and joined by the dictionary, all 90 answers were right, with large margins.
- **Work done once.** Pieces processed apart and reused by their ids gave the same scores as processing the combined context in one pass, at a fraction of the time (about 3 s instead of about 220 s per question on a CPU).
- **Rules and "none" by the structure.** Where an answer lies outside the first scope, the dictionary widened the scope step by step and decided by itself when none exists; with the view cut to what it had found, all 140 answers were right. Left to decide alone, the model never concluded that nothing exists.
- **Answers with their derivation.** Templates with several blanks were filled by walking the structure and reading only the bound pieces: 139 of 140 right, each with the record of how it was found.

The experiments' limits (one small model, synthetic data) are stated with them.

Version 1.0.2. A full description and the API at a glance are in the [repository](https://github.com/EnisOlgac/Triordinal.ScopedDictionary).

```python
from triordinal.scoped_dictionary import ROOT, child_of, next_exponent, parent_of, roots, value

doc = next(roots())                  # (1, 4), value 5: the root of a separate context
v = next_exponent(5)                 # first active child of 5
child_of(5, v)                       # 13
parent_of(13)                        # 5: (3n + 1) >> tzcnt(3n + 1)

from triordinal.scoped_dictionary import ScopedDictionary

sd = ScopedDictionary()
doc = sd.open_context()              # 5
t = sd.add(doc, {1: "text"})         # 13, text in cell 1 (the integer 26)
sd.define(doc, "lang", "en")
sd.lookup(t, "lang")                 # "en"

from triordinal.scoped_dictionary.html import parse_html

doc = parse_html('<html><body><div id="main"><p>Hello <b>world</b></p></div></body></html>')
main = doc.find_by_id("main")        # 11
doc.text(doc.sd.children(main)[0])   # "hello <b>world</b>"

from triordinal.scoped_dictionary.model import build_view, scope

view = build_view(doc.sd, scope(doc.sd, main), tokenize)   # tokenize: text -> list of ids
view.input_ids, view.positions       # for the model
view.allowed(a, b)                   # may model token a attend to model token b
view.cache_keys                      # the ids of the segments
```

License: AGPL-3.0, or a commercial license from the author (see the repository).
