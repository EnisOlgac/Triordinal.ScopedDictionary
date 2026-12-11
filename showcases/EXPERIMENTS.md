# Experiments: what a model can do with a scoped context

These experiments show what ScopedDictionary makes possible when a language model answers questions about structured text. Each run asks the same kind of question twice: once with the text given to the model as one flat context, and once with ScopedDictionary deciding what the model sees. The scripts are in this folder; every answer is checked against the dictionary's own result.

## Setting

**Data.** Four fictional group registers of a company, about 70 notes each. Groups contain groups or cases; some groups name the team that handles their cases. The rule: a case goes to the team named by its nearest enclosing group, so a nearer group overrides one further up. Six teams. Example notes:

```text
Group R4T is the top group. Its cases go to the Harbor team.
Group T3I is part of group R4T. Its cases go to the Cobalt team.
Group E4J is part of group T8M. Its cases go to the Harbor team.
Case G7X is part of group M6J.
```

**Model.** Qwen2.5-0.5B, used as it is: no fine-tuning, no examples in the prompt unless a run says so.

**Scoring.** No text is generated. Every answer option is scored by the mean log-probability of its tokens after `Question: ...\nAnswer:`, and the highest score is the model's answer. The *margin* is the distance between the best and the second-best score; an answer with a margin of at least 1.0 counts as confident.

**Terms.**

| Term | Meaning |
|---|---|
| Flat context | All notes as one text, read front to back; the model sees everything |
| Scope | A case's path up to the top: every group that contains it |
| Cut | The path only from the group that names the team (`defined_at`) down to the case: one team in view |
| Asked structurally | The dictionary splits the question and decides where each part is asked; the model reads one small view per part, and the parts are joined outside the model |
| Exact answer | What the dictionary computes itself (`lookup`, `defined_at`) |

Each note is a token with a fixed CTG id. Its keys and values are computed once, in its own register, with its ancestors in view, and reused by id. A selection restricts what the *question* attends to; the cached notes keep what they computed when they were built. Answers from reused caches are checked against a full pass and agree within 1e-3.

## Runs 1–2: names that hold, work that is reused

A note gets the same id wherever it appears: case R4W is 2395 in its own register and in any merge. So the model's work on a note is done once and reused, and registers built apart can be combined by id without processing them again. The combined result equals a full pass over the combined text.

| What we want | Flat context | ScopedDictionary |
|---|---|---|
| A name for a note that holds everywhere | A position in the text, which changes when anything is added in front | A CTG id fixed by the context number and the note's place |
| Combine four registers built apart | Process the combined text again | Use each note's cache as it is, by id |
| Answer a new question about an old context | Process the context again, or keep a prefix cache per arrangement | Process only the question |
| Cite the source of an answer | A text span, valid for this prompt only | The note's id, valid in every context that contains it |

Runs 1–2 gave no gain in accuracy: with the whole context in view, the model was near chance either way. The gain came when the question stopped seeing everything.

## Run 3: the question sees only its selection

What the question sees decides the answer more than how it is encoded. Example: *Which team handles case G7X?*

| Context | Notes in view | Answer |
|---|---|---|
| Flat, the whole register | all 63 | Quill (named nowhere on G7X's path) |
| Scope | R4T (Harbor), T3I (Cobalt), T8M, E4J (Harbor), M6J, G7X | Cobalt (the team E4J overrides) |
| Cut | E4J (Harbor), M6J, G7X | **Harbor** (exact) |

Under the cut every question about a case's team was answered correctly. On a single path, the structured scope and the same notes as flat text gave identical scores: the errors came from what was in view, not from the encoding. Questions in the other direction (*Which of these cases does the Quill team handle?*) still failed, because they need several branches at once.

## Run 4: questions asked structurally

*Which of these cases does the Quill team handle? R4W, I2R, S1M, V9N.* Asked structurally, it becomes four questions, *Which team handles case X?*, each under its own cut: R4W → Juniper, I2R → Harbor, S1M → Ember, V9N → Quill. The dictionary picks the case that answered Quill: V9N, the exact answer. The flat contexts and the cut with all four options in view answered wrongly.

Asked structurally, every question of the run was answered correctly, each with a clear margin, so a right answer could be told from a guess. In the flat context many wrong answers were confident.

| What we want | Flat context | ScopedDictionary |
|---|---|---|
| Answer across several branches | The model keeps each branch apart in one pass | One question per branch, joined outside the model |
| Know whether to trust an answer | No: wrong answers often have large margins | Yes: structured answers have large margins |
| Find the step that failed | Not visible | Every sub-question is logged with the exact answer |

## Run 5: other words, and yes/no claims

The same structure and ids in other words: every note, the rule and every question paraphrased.

| | Data's own wording | Other words |
|---|---|---|
| Note | Group Q2J is part of group M6B. Its cases go to the Ember team. | The Ember team handles the cases of group Q2J. Within group M6B sits group Q2J. |
| Question | Which team handles case R1L? | Case R1L is handled by which team? |

Questions asked structurally stayed correct in both wordings, all but one in other words, and that one had a small margin (0.24, against 2.25 for the same question in the data's wording). Flat contexts were mostly wrong in both.

Single yes/no claims (*Does the Quill team handle case R1L?*) did not hold: in the data's wording the model leaned to yes, in other words to no, in every context. Compared with each other, the true claim was ranked above a false one in nearly nine cases out of ten under the cut, and at about chance in a flat context. A claim is checked by asking the case's team under its cut and comparing outside the model; that was right in all but one case, again with a small margin.

## Run 6: answers that are sets

| Question | Exact answer | Asked structurally |
|---|---|---|
| Which teams handle cases in group M6B? | Ember, Harbor, Juniper, Quill | One question per case under M6B, each under its cut; the union outside the model |
| Which teams are named by groups that contain case C3C, directly or indirectly? | Juniper, Quill | The dictionary lists the groups that name a team on C3C's path; the model reads each one's team under its cut |

Asked structurally, all 38 sets were exact, nothing missing and nothing added, and every sub-answer was right with a clear margin. Asked team by team as yes/no, few sets were exact in the scope and none with all registers in view. Within the scope the model still ranked a member above a non-member in about nine cases of ten.

## Run 7: a second structure and dot notation

A team table is added as its own context. A team is an odd number v; its attributes are cells of v's pillar: Location at 2²·v, Lead at 2³·v, Workinghours at 2⁴·v. Every group that names a team holds the team's v. A dot expression is therefore an integer address:

| Expression | How the dictionary resolves it | Value |
|---|---|---|
| `Cobalt.Lead` | Cobalt's v = 14563, Lead is e = 3: cell 14563 · 2³ = 116504 | Mara Voss |
| `R4W.team` | `defined_at(R4W)` gives the group; its cell 2 holds the team's v | the team's v |
| `R4W.team.Lead` | that v, shifted by 3 | that team's lead |

*Who leads the team that handles case R4W?* Asked hop by hop (hop 1: the team, under R4W's cut; hop 2: only that team's lead sentence in view), with the join made outside the model, the forward and backward questions were all answered correctly and the yes/no claims all but one, which had a small margin. With register and table in one view, leaving the join to the model, it was at chance. Writing the question as a dot expression (*What is R4W.team.Lead?*) did not help an untrained model.

## Run 8: from a question to an address

Here the model is only the translator. It never sees the registers. For a question in plain language it chooses among six expressions, `X.team`, `X.team.Location`, `X.team.Lead`, `X.team.Workinghours`, the same with another case, or `none`, and the dictionary evaluates the one chosen. Questions come in three wordings, from the data's own ("Who leads the team that handles case R1L?") to everyday ones ("Case R1L needs a decision from the person heading the team in charge of it. Who is that?"). Some questions cannot be written in the notation: near misses such as "Who is the deputy lead of the team that handles case R1L?" and far ones such as a team's budget. Their right answer is `none`. Three conditions: the question alone, with a description of the notation, and with the description plus two worked examples.

| | Result |
|---|---|
| Which attribute is asked (with the examples, ignoring `none`) | 66, 64 and 69 of 70 in the three wordings |
| Questions about a case that is in no register | When translated, the dictionary answers "unknown" |
| Facts back into a sentence | 70 of 70 |
| Questions the notation cannot express, question alone | Mapped to `X.team`, often with a confident margin |
| The same, with the description | `none` never chosen; "deputy lead" mapped to `Lead` in 65 of 70 |
| The same, with the examples | `none` chosen often, but also for 49 of 70 questions that have an answer |

The model recognises what is asked but cannot be relied on to refuse: whether it answers `none` depends on the condition, not on the question. Compared directly (the same case asked once answerably and once as a near miss), the model favoured `none` more for the near miss in 66 of 70 cases in the data's wording, 49 in the second wording and 30 in the everyday wording (chance 35). Margins were small throughout, so here they give no signal.

## Run 9: from prose to the register

Here the model builds the structure. For every note it answers two questions: which group directly contains the item (one of several groups, or `none`), and which team the note names for the group itself (one of six teams, or `none`). The answers are put together into a register, and the data's 70 questions are answered from it by the rule, outside the model. Conditions: the note alone, or the note with the two notes before and after it. A third wording mentions more in each note: the group's own group, and for half of the groups without a team, the team named higher up ("Group Q3A above it names the Lantern team").

| Notes in view | Parent right | Team right | Teams named where the note names none | Data questions right from the rebuilt register |
|---|---|---|---|---|
| One note, data's wording | 265/268 | 184/184 | 0 | **70/70** |
| One note, second wording | 264/268 | 184/184 | 0 | **70/70** |
| One note, third wording | 112/268 | 129/184 | 55 (all the team named higher up) | 54/70 |
| Five notes, data's wording | 137/268 | 84/184 | 93 | 41/70 |
| Five notes, second wording | 138/268 | 82/184 | 93 | 40/70 |
| Five notes, third wording | 122/268 | 56/184 | 119 | 53/70 |

Asked one note at a time, the model rebuilt the registers so that every data question came out exact; its few errors (the top group, which no group contains) had small margins, while right answers had large ones. Where a nearby note or a sentence in the note itself offered a group or a team close to the one asked for, the model took it, mostly with a confident margin.

## Run 10: widening the scope from inner to outer

Some questions have no answer in their first scope. The team table gets two shared attributes, a site and a region, and two that only some teams have: an escalation contact (two teams) and a safety officer (one team). The rule: a team's own person, or else one of a team at the same site, or else one of a team in the same region. The scope grows by "or": S0 is the case's team, S1 adds the teams at the same site, S2 the teams in the same region. For safety officers, no team in region North has one: there the answer is that none exists. 140 questions: 70 for contacts, 70 for safety officers.

| Condition | Contacts right | Safety officers right |
|---|---|---|
| `expand`: the dictionary stops at the first scope where the cell exists; the model reads that scope | 52/70 (region 6/24) | 40/70 (site 0/6, region 0/24) |
| `expand+cut`: as `expand`, but the view is cut to the binding: the case's path, the holding team and its one sentence | **70/70** | **70/70** |
| `steps`: the model is asked at S0, S1, S2 and stops at its first answer that is not `none` | 20/70 | 11/70 |
| `first`: S0 only | 20/70 | 11/70 |
| `all`: the whole table with the rule | 7/70 | 0/70 |

The dictionary found the right scope for all 140 questions, and answered the 29 questions with no safety officer by the structure alone. When the model was left to decide when to widen the scope (`steps`), it never answered `none`: it named the own team's lead at S0, and named a person for all 29 questions where none exists. In the widened scope the model often chose a person of a neighbouring team, a lead (Nadia Okafor, 18 of the wrong contacts) or the other attribute of the right team (the escalation contact asked as safety officer). Cut to the binding, every answer was right, the right person ahead of the second option by at least 4.18 in log-probability. Each step of the expansion added 68 to 79 cached tokens; a flat prompt processes 309 to 388 tokens again at each step.

## Run 11: filling the blanks of a template

Run 10's data and questions, each turned into a template with four blanks, filled in a fixed order: the team that handles the case (?T), the team whose person stands in (?H), the person (?P) and the site of ?H (?S). ?T is found by walking up the case's ancestry to the group that names the team. ?H is found by a navigated search in the team table, one ring at a time (own team, site, region): a team's block is entered only if the team belongs to the new ring and has the role's cell, and no team is searched twice. ?P and ?S are read by the model, each from its own view cut to the binding; for comparison also from the whole scope where ?H was found. Every move is recorded, so each answer comes with its derivation.

| Blank | From the binding | From the whole scope |
|---|---|---|
| ?P, contacts | **70/70** (lead at least 4.18) | 52/70 |
| ?S, contacts | **70/70** (lead at least 0.72) | 29/70 |
| ?P, safety officers | **70/70** (lead at least 4.20) | 40/70 |
| ?S, safety officers | **69/70** (lead at least 0.11) | 29/70 |

The one error: for case I2R, whose own team holds the safety officer, the model chose the site Atrium over Beacon by 0.11. From the whole scope it answered Atrium for every site question. The cut views held about 160 tokens, the whole scopes 312 to 338. The walk up took 2.8 steps on average; the navigated search visited 19.6 vertices of the table on average, against 40 for a walk over all of it.

## Summary

| Ability | Flat context | ScopedDictionary | Run |
|---|---|---|---|
| Stable names for notes and attributes | No | CTG ids, the same in every instance | 1–2, 7 |
| Contexts built apart and combined | Process again | Reuse by id, equal to a full pass | 1–2 |
| Keep unrelated text out of view | No | The question sees its selection only | 3 |
| Apply an override rule (nearest definition) | Left to the model | Done by the dictionary | 3–4 |
| Questions across several branches | One pass over everything | One question per branch, joined outside | 4 |
| Know when to trust an answer | Not from the answer | From its margin | 4–5 |
| Robust to wording | Mostly wrong in both wordings | Held in both when asked structurally | 5 |
| Reject a false claim | At chance, even by comparison | Asked structurally: all but one, flagged by its margin | 5 |
| Exact sets | Almost never | Always, when asked structurally | 6 |
| Join with a second structure | At chance | Exact hop by hop | 7 |
| Translate a question into an address | — | The asked attribute mostly found; refusing a question that does not fit is not reliable | 8 |
| Build the structure from prose | — | Exact when asked one note at a time; not with several notes in view | 9 |
| Widen the scope until an answer exists, or conclude that none does | The model never concludes `none` | The dictionary finds the scope and decides "none exists"; read from the binding, exact | 10 |
| Fill a template with several blanks | — | 139 of 140 templates, each with its derivation | 11 |

## Lessons learned

These lessons hold for the runs above: one small model, used as it is, on synthetic registers.

1. **What is in view decides more than how it is encoded.** The same notes, structured or flat, gave the same scores on a path (run 3); a note alone was read correctly where the same note among its neighbours was not (run 9).
2. **Ask small questions and join outside the model.** Every question that was split into one question per branch, hop or note, with the results joined by the dictionary, came out exact or nearly so (runs 4, 6, 7, 9). Leaving the join to the model gave many wrong answers (run 4) or answers at chance (run 7).
3. **The dangerous errors are near matches.** Wrong answers were rarely random: the team a nearer group overrides (run 3), the inherited team or the group one step too far up (run 9), the attribute next to the one that does not exist (run 8). Near matches often came with confident margins.
4. **A margin is a signal only when the view is focused.** With one relevant fact in view, right answers had large margins and wrong ones small (runs 4, 5, 9 with one note). With near matches in view, right and wrong answers had the same margins (run 9 with five notes).
5. **A single yes, no or none is a lean, not a verdict.** Whether the model said yes (run 5) or none (run 8) depended on the wording or the prompt more than on the claim. Comparing two answers to the same question was more reliable than either answer alone (runs 5, 8).
6. **Wording matters even when the structure is the same.** One paraphrase turned a right answer into a wrong one (run 5); two phrasings of the same fact gave very different extraction errors (run 9).
7. **Rules, joins and refusals belong to the structure.** The override rule (`defined_at`), the join through a second structure (dot expressions resolved by arithmetic) and the answer "unknown" for a case that does not exist are exact in the dictionary (runs 3, 7, 8). The model contributes what it does well: reading one note, naming what a question asks for.
8. **A notation helps the dictionary, not an untrained model.** Asking in dot notation did not help (run 7); without a description the model mapped almost every question to `X.team` (run 8).
9. **Let the structure bind, and give the model only the binding.** Where the dictionary had found the holding team, the model read the person right from the whole scope in 63 of 111 cases and from the binding in all 111 (run 10; the other 29 questions were answered "none exists" by the structure); the same held for a second blank (run 11). Deciding when to widen a scope, and concluding that nothing exists, was left to the dictionary: the model never concluded it (run 10).

## What these runs do not show

- One small model, used as it is; no larger model, no training.
- Synthetic registers with a fixed vocabulary; real documents are less regular.
- The model still reads the prose, so results depend on the wording (run 5 tests this).
- In runs 1–8, 10 and 11 the structure is given; run 9 builds it from notes of one regular form.
- In runs 10 and 11 the scopes come from two shared attributes and the order of the blanks is fixed; other templates and orders are not tested.

## Reproducing

The scripts and data are in this folder; they are part of the repository, not of the packages. From the repository's root:

```text
pip install -r showcases/requirements.txt
cd showcases
python run_sd_cache.py     # runs 3–5 (the conditions of runs 3 and 4 are included)
python run_sd_sets.py      # run 6
python run_sd_attr.py      # run 7
python run_sd_addr.py      # run 8
python run_sd_extract.py   # run 9
python run_sd_expand.py    # run 10
python run_sd_walk.py      # run 11
```

The scripts use the ScopedDictionary package of this repository (`../python/scoped_dictionary`; `--sd` points elsewhere). `lm.py` holds the model side: loading the model, a pass with a custom attention mask and positions, and processing one segment on top of cached keys and values. Each script has `--dry` (everything except the model; no torch needed) and writes a JSON file and a report to `results/`. The model runs on the CPU by default; set `SD_DEVICE=cuda` (or `mps`, `auto`) to use a GPU.

The four registers in `data/` were generated by the earlier structctx experiments (seeds 0 and 1). Runs 1–2 used structctx's own scripts, which are not included here.
