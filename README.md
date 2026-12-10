# Triordinal.ScopedDictionary

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25073599.svg)](https://doi.org/10.5281/zenodo.25073599)

ScopedDictionary keeps structured context in order: the sections of a document, the notes of a register, the elements of a web page. Every piece gets a permanent name, the same wherever it appears, and the dictionary keeps what contains what. Whatever is defined at a group (an owner, a setting, an access class) applies to everything below it, until a lower group says otherwise, just as names do in the nested scopes of a program.

For a language model, it builds exactly the view a question needs: only the relevant pieces, in order, with their context. The model's work on a piece is computed once and reused wherever that piece appears.

## What it is good for

- **Focused questions.** A model sees the few pieces a question is about, not the whole document. In [the experiments](showcases/EXPERIMENTS.md), a small model answered correctly when shown one path through a register, and mostly wrongly when shown all of it.
- **Work done once.** Documents built separately can be combined without renaming anything, and each piece's cached computation stays valid in the combination.
- **Rules defined once.** An owner, a setting or a security class set at a group reaches everything below it, and can be overridden lower down.
- **Access by class.** A reader's view contains only the pieces their class may see. What is not in the view, the model never sees.
- **Answers with sources.** Every piece's name is permanent, so an answer can cite exactly the piece it came from, in any context.

## How it works, in short

Every piece is a token whose id is a node of the Canonical Triple-Graph (CTG), a fixed structure on the odd integers, so ids are the same in every instance. What contains what is kept by [Triordinal DTree](https://github.com/EnisOlgac/Triordinal). What belongs to a token (its text, its attributes, other data) is stored at integers derived from its id, and definitions are inherited down the structure. A selection of tokens becomes model input whose attention and positions depend only on each token's ancestry, which is why a token's cached keys and values can be reused in every context that contains it. The sections below describe each part.

Version 1.0.0, in Python and C#.

## Identity: CTG ids

The CTG is a fixed directed graph on the positive odd integers, the same in every instance. An odd m not divisible by 3 is *active*. For an active m and an exponent v ≥ 1 with 2^v·m ≡ 1 (mod 3), the odd integer (2^v·m − 1)/3 is a child of m: for m ≡ 1 (mod 3) the exponents are even, for m ≡ 2 (mod 3) odd. Consecutive children of m differ by n → 4n + 1. Every odd n other than 1 has exactly one parent, (3n + 1) >> tzcnt(3n + 1), and its exponent is tzcnt(3n + 1): parent and exponent are computed with shifts and adds.

A token's id is the next active child of its parent when the token is created. Children divisible by 3 are skipped, because they could have no children of their own. Example: the children of 13 are 17, then 69 (divisible by 3, skipped), then 277. Every id is also an address, the nested pair (parent address, exponent) down to the root 1; `address_of(11)` gives ((((1, 4), 3), 2), 1).

- **Contexts.** A context (a document, a session, a register) is a child of the root 1. Context number k always has the same id: 5, 85, 341, 5461, … for k = 0, 1, 2, 3. Contexts with different numbers have disjoint ids in every instance, so contexts built apart can be merged without renaming anything.
- **Birth addresses.** A token keeps its id when the structure moves it. The id records where the token was created (`birth_parent`); the current parent comes from the structure (`parent`). New children of a moved token are still allocated in its own block, so ids stay unique.
- **No reuse.** Ids are never reused, not even after a deletion.

## Pillars: what belongs to a token

Even integers are never tokens. Every even integer is 2^e·n for exactly one odd n and one e ≥ 1, so **every odd integer has a pillar of its own**: the cells 2^e·n for e = 1, 2, 3, … This holds for every token, whatever its place in the structure (a context, a token with children, a token without children), and also for the odd integers divisible by 3 that are never allocated as tokens. Cell e of token t is the integer t << e, and an integer decodes back as t = n >> tzcnt(n), e = tzcnt(n).

The pillar holds what belongs to the token. Content is addressed by the token's identity and a small index, and the cells of different tokens never share an integer.

- **Cell 1 (the integer 2t) is the token's text: what a language model reads.** `build_view` turns the text in cell 1 into model tokens (unless a `text` function is given), and the HTML front end stores each element's text there.
- **Cells 2, 3, … (4t, 8t, …) hold everything else:** attributes, links to other tokens, any data an application keeps. The dictionary stores and returns them, but a model view does not read them; the HTML front end puts an element's attributes there, as `name/value`.

## Structure

The current structure is a Triordinal DTree whose vertices are named by the ids. It provides:

- **Containment.** `is_ancestor(u, v)` is answered by DTree's reachability query, not by walking up from v.
- **Reading order.** `reading_order()` and `subtree(t)` list tokens in document order; a subtree is a contiguous stretch of that order.
- **Common ancestors.** `common_ancestor(tokens)` gives the deepest token containing all of them.
- **Changes.** `add`, `add_after`, `add_before`, `move` (a token with its subtree, ids unchanged) and `delete` (a token with its subtree).

## Definitions with inheritance

`define(t, name, value)` binds a name at a token. `lookup(t, name)` returns the binding of the nearest token, from t up through its ancestors, that defines the name; a nearer definition overrides one further up. `defined_at(t, name)` returns the token whose definition applies. This is the scoping rule of nested blocks in programming languages, applied to any structured context: a group that names a team hands that team to everything below it until a lower group names another.

Inheritance is what makes access by classes simple. A security class defined at a group applies to everything below it, a lower group can set its own, and `lookup` gives every token its class without the class being stored on each token. A selection for a reader is then the tokens whose class the reader may see, and a model view built from it contains nothing else:

```python
from triordinal.scoped_dictionary import ScopedDictionary

LEVEL = {"public": 0, "internal": 1, "confidential": 2}

sd = ScopedDictionary()
kb = sd.open_context(0)
sd.define(kb, "class", "internal")
hr = sd.add(kb, {1: "Personnel"})
sd.define(hr, "class", "confidential")
pay = sd.add(hr, {1: "Salaries"})          # inherits "confidential" from hr
faq = sd.add(kb, {1: "Office hours"})      # inherits "internal" from kb

allowed = [t for t in sd.reading_order() if LEVEL[sd.lookup(t, "class")] <= LEVEL["internal"]]
# [kb, faq]: hr and pay are not in any view built from this selection
```

A segment's cached keys and values are computed with its ancestors in view. So when views for different classes share caches, a token should not be given a less restrictive class than its ancestors.

## Model interface

`build_view(sd, tokens, tokenize, ...)` turns a selection of tokens into the input of a language model. Each selected token is a *segment*: its text, split into model tokens by any tokenizer. The view gives, as plain lists:

- **Input ids:** an optional header, then the segments in reading order, then an optional tail (a question, an answer).
- **Attention:** a segment sees the header, its selected ancestors and itself; segments in different branches do not see each other.
- **Positions:** a segment starts right after its nearest selected ancestor (`"tree"`, the default), or additionally `gap` positions further per block index j taken from its id (`"block"`), so that siblings start apart. Either way a segment's positions depend only on its ancestry and its own id.
- **Cache keys:** each segment carries its dictionary id.

Because a segment's attention and positions depend only on its ancestry, its cached keys and values are the same in every view with the same header and the same ancestors, also in another dictionary into which its context was merged. `with_tail(ids, sees=...)` appends a question that attends only to the named segments (for example `path(sd, t)`, a token and its ancestors), with the same result as a view of those segments alone. `scope(sd, t)` and `path(sd, t)` are the two built-in selections.

## HTML front end

`parse_html(html, sd=None, context=None)` reads an HTML document into a new context:

- structural tags (html, body, div, p, …) become tokens;
- inline tags (b, em, a, span, …) create no token and stay, as written, in the text of the enclosing element;
- void tags (img, br, …) become tokens without children;
- elements whose end tag may be omitted (li, p, td, …) are closed when a tag opens that ends them;
- text is normalized (lower case, white space collapsed) and stored in cell 1, attributes as `name/value` in cells 2, 3, …

The result keeps each token's tag and an index of attribute values, with `find_by_id`, `find_by_class`, `find_by_attr` and `find_by_attr_key`.

## Examples

```python
from triordinal.scoped_dictionary import ScopedDictionary, decode

sd = ScopedDictionary()
reg = sd.open_context(0)                                   # 5: context number 0, in every instance
top = sd.add(reg, {1: "Group R4T is the top group."})      # 13
grp = sd.add(top, {1: "Group T3I is part of group R4T."})  # 17
case = sd.add(grp, {1: "Case G7X is part of group T3I."})  # 11
other = sd.add(top, {1: "Group Q2J is part of group R4T."})  # 277 (69 is skipped)

sd.define(top, "team", "Harbor")
sd.define(grp, "team", "Cobalt")
sd.lookup(case, "team")             # "Cobalt": the nearest definition overrides Harbor
sd.defined_at(case, "team")         # 17
sd.lookup(other, "team")            # "Harbor": inherited from 13
sd[22]                              # cell 1 of 11: "Case G7X is part of group T3I."
decode(22)                          # (11, 1)
sd.is_ancestor(top, case)           # True
sd.common_ancestor([case, other])   # 13
```

```python
from triordinal.scoped_dictionary.model import build_view, path

tokenize = str.split                                       # a stand-in: in practice the model's tokenizer
view = build_view(sd, path(sd, case), tokenize)
[s.cache_key for s in view.segments]                       # [5, 13, 17, 11]
question = view.with_tail(tokenize("Question: Which team handles case G7X?"), sees=[grp, case])
```

```python
from triordinal.scoped_dictionary.html import parse_html

doc = parse_html('<html><body><div id="main"><p>Hello <b>world</b></p></div></body></html>')
div = doc.find_by_id("main")       # 11
doc.attributes(div)                # ["id/main"], stored in cell 2: the integer 44
p = doc.sd.children(div)[0]        # 7
doc.text(p)                        # "hello <b>world</b>", in cell 1: the integer 14
```

## API at a glance

| | Python | C# |
|---|---|---|
| Contexts | `open_context`, `contexts` | `OpenContext`, `Contexts` |
| Tokens | `add`, `add_after`, `add_before`, `move`, `delete` | `Add`, `AddAfter`, `AddBefore`, `Move`, `Delete` |
| Pillar cells | `set_cell`, `cell`, `cells`, `sd[n]` | `SetCell`, `Cell`, `Cells`, `sd[n]` |
| Definitions | `define`, `undefine`, `lookup`, `defined_at` | `Define`, `Undefine`, `Lookup`, `TryLookup`, `DefinedAt` |
| Structure | `parent`, `birth_parent`, `children`, `context_of`, `depth`, `is_ancestor`, `common_ancestor`, `subtree`, `reading_order` | `Parent`, `BirthParent`, `Children`, `ContextOf`, `Depth`, `IsAncestor`, `CommonAncestor`, `Subtree`, `ReadingOrder` |
| Portable form | `to_dict`, `from_dict` (ids as decimal strings) | — |
| Addresses | `address_of`, `parent_of`, `exponent_of`, `child_of`, `next_exponent`, `block_index`, `cell`, `decode`, `roots` | `Ctg.ParentOf`, `Ctg.ExponentOf`, `Ctg.ChildOf`, `Ctg.NextExponent`, `Ctg.BlockIndex`, `Ctg.Cell`, `Ctg.Roots`, `Address.Of` |
| Model interface | `build_view`, `ModelView.with_tail`, `scope`, `path` | `Model.BuildView`, `ModelView.WithTail`, `Model.Scope`, `Model.Path` |
| HTML front end | `parse_html` | `HtmlFrontEnd.Parse` |

Ids are Python integers and C# `BigInteger`s: they grow with depth and with the number of siblings, about 0.75 bits per level and 3 bits per sibling.

## What the package does not do

- It does not run a language model. The model interface produces token ids, attention rules and positions as plain lists; loading a model, building caches and scoring answers are left to the application (the scripts in [`showcases/`](showcases/EXPERIMENTS.md) show one way).
- It keeps trees. References between tokens, for example from a group to a team in another context, can be stored as ids in cells, but the dictionary does not follow them or answer questions across them.
- The HTML front end is its only parser.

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

```
dotnet build Triordinal.ScopedDictionary.slnx
dotnet run --project csharp/Triordinal.ScopedDictionary.Tests
```

## References

- E. Olgac, *The Canonical Triple-Graph: A Structural Organization of the Positive Integers*, preprint, Zenodo, 2026, https://doi.org/10.5281/zenodo.17909390. The address space of the ids.
- E. Olgac, "Topology and Structure of Directed Trees: An Incremental Encoding," *Artificial Intelligence*, IntechOpen, Dec. 11, 2025, https://doi.org/10.5772/intechopen.1013408. The method behind Triordinal DTree, which keeps the structure.

## Citing

To cite the software, use its Zenodo archive: E. Olgac, *Triordinal.ScopedDictionary*, Zenodo, 2026, https://doi.org/10.5281/zenodo.25073599 (all versions; the record of each version has its own DOI). GitHub's "Cite this repository" button uses [`CITATION.cff`](CITATION.cff).

## License

ScopedDictionary is dual-licensed:

- under the [GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0), or
- under a commercial license for use outside the terms of the AGPL, for example in closed-source
  products or services; see [COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md).

Triordinal DList and DTree, on which it depends, are MIT-licensed.
