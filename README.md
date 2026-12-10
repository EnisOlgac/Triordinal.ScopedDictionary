# Triordinal.ScopedDictionary

ScopedDictionary gives every token of a context an identity in the Canonical Triple-Graph
(CTG) and keeps the structure of the context in [Triordinal DTree](https://github.com/EnisOlgac/Triordinal).

- **Identity.** A token is a node with a CTG address: the nested pair (parent address, exponent),
  its integer (2^v m − 1)/3 computed on demand. The address is fixed a priori and the same in every
  instance; separate contexts are separate children of the CTG root (5, 85, 341, 5461, …), so
  contexts built apart can be merged without renaming. A token keeps its birth address when the
  structure moves it.
- **Pillars.** The even integers 2^e·v above a token v hold what belongs to it (text, attributes,
  other data); an integer t decodes as v = t >> tzcnt(t), e = tzcnt(t).
- **Structure.** Containment, reading order, moves and common ancestors come from Triordinal DTree.
- **Model interface.** A selection of tokens becomes the input of a language model: model token
  ids, an attention rule in which each token sees only its ancestors, and tree positions that
  depend on the ancestry alone—so the cached keys and values of a token, stored under its id, are
  valid in every context that contains its ancestors. Identical to the masks and positions of the
  structctx experiments.

Status: pre-release. Version 0.2.0: the address layer and the dictionary, in Python and C#.

```python
from triordinal.scoped_dictionary import ScopedDictionary

sd = ScopedDictionary()
doc = sd.open_context()                  # 5: context number 0, the same id in every instance
html = sd.add(doc, {1: "html"})          # 13, its text in cell 1: the integer 26
body = sd.add(html, {1: "body"})         # 17
sd.define(doc, "lang", "en")
sd.lookup(body, "lang")                  # "en": inherited from the nearest ancestor that defines it
sd.common_ancestor([html, body])         # 13
sd[34]                                   # "body": cell 1 of 17
```

## Packages

| | Python (PyPI, import) | NuGet (namespace) | Depends on |
|---|---|---|---|
| ScopedDictionary | triordinal-scoped-dictionary (triordinal.scoped_dictionary) | Triordinal.ScopedDictionary (Triordinal.ScopedDictionary) | Triordinal DTree, DList |

## Experiments

ScopedDictionary was tested on fictional group registers (nested groups, cases, and teams that a nearer group can override), with a small language model (Qwen2.5-0.5B) used as it is. The same questions were asked with the notes given to the model as one flat context and with ScopedDictionary deciding what the model sees.

- **Stable names and reuse.** Every note has a fixed CTG id, so its cache is built once and reused in any combination of contexts, with the same result as a full pass.
- **Only what the question needs.** When a question attends only to the path from the group that names the team down to the case, the model answers correctly; with the whole register in view it does not.
- **Questions asked structurally.** Questions across several branches, set answers and lookups into a second structure are split into small questions, one per branch or hop, and joined outside the model. Asked this way, the answers were exact, and every doubtful one was flagged by a small margin.
- **Addresses instead of positions.** An attribute such as `Cobalt.Lead` is an integer address, so the dictionary resolves `R4W.team.Lead` by arithmetic and the model reads one sentence per step.
- **The model as translator and builder.** The model mostly finds which address a question asks for, but cannot be relied on to say that a question does not fit. Asked one note at a time, it rebuilt the registers from their prose notes so that every test question came out exact; with several notes in view, it did not.

The runs, examples, and their limits are described in [showcases/EXPERIMENTS.md](showcases/EXPERIMENTS.md).

## Tests

```
cd python/scoped_dictionary
python -m unittest discover -s tests -v
```

## Reference

E. Olgac, *The Canonical Triple-Graph: A Structural Organization of the Positive Integers*,
preprint, Zenodo, 2026, https://doi.org/10.5281/zenodo.17909390.

## License

ScopedDictionary is dual-licensed:

- under the [GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0), or
- under a commercial license for use outside the terms of the AGPL, for example in closed-source
  products or services; see [COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md).

Triordinal DList and DTree, on which it depends, are MIT-licensed.
