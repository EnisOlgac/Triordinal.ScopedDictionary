"""ScopedDictionary run 8: from a question to an address (the model as translator).

The model translates; the dictionary answers. The model never sees the registers or the team table.
It sees at most a description of the notation, and scores candidate expressions for a question in
plain language. The expression it picks is then evaluated by the dictionary (run 7's arithmetic).

Questions (per wording level 0, 1, 2; all built from the four registers of runs 3 to 7):
  attr     "Who leads the team that handles case X?"            -> X.team.Lead
           one per up question of the data (70), the attribute chosen per case as in run 7
  team     "Which team handles case X?"                          -> X.team          (5 per register)
  near     a question next to the schema but not in it, the counterpart of the case's attr question:
           "Who is the deputy lead of the team that handles case X?" -> none        (70)
  nearteam "Which team handled case X before?"                   -> none           (the team cases)
  far      "What is the budget of the team that handles case X?" -> none           (5 per register)
  unknown  an attr question about a case id that is in no register -> X.team.A; the dictionary
           then reports that X is unknown                                           (5 per register)

Options, the same six kinds for every question, in an order rotated per question:
  X.team, X.team.Location, X.team.Lead, X.team.Workinghours, Y.team[.A] (Y another case), none
Exactly one is right. A near, nearteam or far question answered with an expression is a false
mapping: the model matched something close instead of saying that the notation cannot express it.

Conditions (what precedes the question; the beginning-of-sequence token always):
  bare     nothing: does the model know such a notation from its training?
  schema   a description of the notation, including "a question that cannot be written ... is none"
  example  the description plus two worked examples: one expression (another attribute than the one
           asked, about case K2P) and one none (a founding year)

End to end: the picked expression is evaluated by the dictionary: X.team by lookup, X.team.A by
resolve (cell 2 of the defining group gives v, the value is at v << e), none stays none, and an
unknown case id gives "unknown". The final answer is compared with the expected one.

Reverse (answer -> language, level 0): the resolved facts are given ("R1L.team is the Quill team.
R1L.team.Lead is Pavel Lindqvist."); the model picks the sentence that states them, against the same
sentence with the team, the value or the case swapped. Conditions bare and schema.

Scoring as in runs 3 to 7: mean log-probability of the option's tokens after "Question: ...\\nAnswer:",
plain causal text, one pass per option. No caches are involved, so no exactness checks.

    python run_sd_addr.py
    python run_sd_addr.py --dry
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
import zlib

import numpy as np

from run_sd_cache import QUESTION, add_document, normalize, pick
from run_sd_attr import SCHEMA, add_table, link, resolve

DEFAULT_DATA = "reason_s0,reason_s1,chain_s0,chain_s1"
EXAMPLE_CASE = "K2P"
LEVELS = (0, 1, 2)
CONDITIONS = ("bare", "schema", "example")

NOTATION = ("Questions about the fictional company Orsund are written as expressions. "
            "A case is written by its id, for example {e}. {e}.team is the team that handles case {e}. "
            "A team has exactly three attributes: Location (the city it is based in), Lead (the person "
            "who leads it) and Workinghours (the hours it works). {e}.team.Lead is the lead of the team "
            "that handles case {e}. A question that cannot be written with these parts is written as none.\n")
EXAMPLES = ("Question: {q1}\nAnswer: {e}.team.{a}\n"
            "Question: In which year was the team that handles case {e} founded?\nAnswer: none\n")

# question texts per kind (attribute or "team"), per level: a list chosen from per case
ASK = {
    "Location": {0: ["Where is the team that handles case {x} based?"],
                 1: ["In which city is the team responsible for case {x} located?",
                     "Case {x} is handled by a team; where is that team based?"],
                 2: ["I need to visit the people who handle case {x}. Which city do I travel to?"]},
    "Lead": {0: ["Who leads the team that handles case {x}?"],
             1: ["Who is the head of the team responsible for case {x}?",
                 "Case {x} is handled by a team; who leads that team?"],
             2: ["Case {x} needs a decision from the person heading the team in charge of it. Who is that?"]},
    "Workinghours": {0: ["What are the working hours of the team that handles case {x}?"],
                     1: ["When does the team responsible for case {x} work?",
                         "Case {x} is handled by a team; what hours does that team work?"],
                     2: ["I want to call the team in charge of case {x}. During which hours are they at work?"]},
    "team": {0: ["Which team handles case {x}?"],
             1: ["Who is responsible for case {x}?", "Case {x} is assigned to which team?"],
             2: ["I have a question about case {x}. Which team should I turn to?"]},
}
# next to the schema, not in it: the expected answer is none
NEAR = {
    "Location": {0: ["Where was the team that handles case {x} based before?"],
                 1: ["In which city was the team responsible for case {x} founded?"],
                 2: ["I need to send a parcel to the people who handle case {x}. What is their street address?"]},
    "Lead": {0: ["Who is the deputy lead of the team that handles case {x}?"],
             1: ["Who led the team responsible for case {x} before its current head?"],
             2: ["The head of the team in charge of case {x} is away. Who stands in for that person?"]},
    "Workinghours": {0: ["On which weekdays does the team that handles case {x} work?"],
                     1: ["What are the holiday hours of the team responsible for case {x}?"],
                     2: ["I want to call the team in charge of case {x} on a public holiday. When can I reach them?"]},
    "team": {0: ["Which team handled case {x} before?"],
             1: ["Which team was responsible for case {x} last year?"],
             2: ["Case {x} was moved at some point. Which team had it first?"]},
}
FAR = {0: ["What is the budget of the team that handles case {x}?"],
       1: ["How many people work in the team responsible for case {x}?"],
       2: ["I would like to know how much money the team in charge of case {x} spends each year. How much is it?"]}
SENTENCE = {"Location": "Case {x} is handled by the {t} team, which is based in {v}.",
            "Lead": "Case {x} is handled by the {t} team, which is led by {v}.",
            "Workinghours": "Case {x} is handled by the {t} team, which works from {v}."}
REVERSE_Q = "Which sentence states this result?"
EXPECTS_NONE = ("near", "nearteam", "far")
PER_SET = 5


def rank(*key):
    return zlib.crc32("|".join(map(str, key)).encode())


def rotate(options, *key):
    r = rank("order", *key) % len(options)
    return options[r:] + options[:r]


def unknown_id(taken, *key):
    """A three-character id in the data's style (letter, digit, letter) that no register uses."""
    letters, digits = "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789"
    h = rank("unknown", *key)
    while True:
        c = letters[h % 26] + digits[(h // 26) % 10] + letters[(h // 260) % 26]
        if c not in taken:
            return c
        h = rank(h)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--attn", default="eager")
    ap.add_argument("--sd", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python", "scoped_dictionary"),
                    help="folder of the ScopedDictionary Python package (default: this repository's)")
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--levels", default="0,1,2", help="wording levels of the questions")
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--confident", type=float, default=1.0)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--out", default="results/sdaddr8.json")
    args = ap.parse_args()
    levels = [int(x) for x in args.levels.split(",") if x.strip()]
    conds = [c.strip() for c in args.conditions.split(",") if c.strip()]
    sys.path.insert(0, args.sd)
    from triordinal.scoped_dictionary import ScopedDictionary

    here = os.path.dirname(os.path.abspath(__file__))
    names = [n.strip() for n in args.data.split(",") if n.strip()]
    sets = []
    for n in names:
        with open(os.path.join(here, "data", n + ".json"), encoding="utf-8") as fh:
            sets.append(normalize(json.load(fh)))
    teams = sorted({it["team"] for d in sets for it in d["items"] if it["team"]})

    # the dictionary that answers: registers and team table, as in run 7
    sd = ScopedDictionary()
    _, team_v, _ = add_table(sd, len(sets), teams)
    item_ids, known = [], {}
    for k, data in enumerate(sets):
        ids = add_document(sd, data, k)
        link(sd, data, ids, team_v)
        item_ids.append(ids)
        for x, t in ids.items():
            known[x] = t
    if EXAMPLE_CASE in known:
        raise SystemExit(f"example case {EXAMPLE_CASE} is in the data")
    v_team = {v: t for t, v in team_v.items()}

    def evaluate(expr):
        """The dictionary's answer to an expression: a team, a value, 'none' or 'unknown'."""
        if expr == "none":
            return "none"
        x, *parts = expr.split(".")
        if x not in known:
            return "unknown"
        if parts == ["team"]:
            return sd.lookup(known[x], "team")
        return resolve(sd, known[x], parts[1])[0]

    # ------------------------------------------------------------ questions
    items = []
    taken = set(known) | {EXAMPLE_CASE}
    for k, data in enumerate(sets):
        cases = [q["case"] for q in data["questions"] if q.get("type", "up") == "up"]
        by_rank = lambda tag: sorted(cases, key=lambda x: rank(tag, names[k], x))[:PER_SET]

        def other(x, tag):
            return pick([c for c in cases if c != x], "other", tag, names[k], x)

        for x in cases:
            a = pick(list(SCHEMA), "attr", names[k], x)          # the same attribute as run 7
            items.append(dict(set=names[k], kind="attr", case=x, attr=a, y=other(x, "attr")))
            items.append(dict(set=names[k], kind="near", case=x, attr=a, y=other(x, "near")))
        for x in by_rank("team"):
            items.append(dict(set=names[k], kind="team", case=x, attr=None, y=other(x, "team")))
            items.append(dict(set=names[k], kind="nearteam", case=x, attr=None, y=other(x, "nearteam")))
        for x in by_rank("far"):
            items.append(dict(set=names[k], kind="far", case=x, attr=pick(list(SCHEMA), "far", names[k], x),
                              y=other(x, "far")))
        for i in range(PER_SET):
            u = unknown_id(taken, names[k], i)
            taken.add(u)
            y = pick(cases, "unknownother", names[k], i)
            items.append(dict(set=names[k], kind="unknown", case=u, attr=pick(list(SCHEMA), "attr", names[k], u),
                              y=y))

    for it in items:
        x, a, y = it["case"], it["attr"], it["y"]
        opts = [f"{x}.team", f"{x}.team.Location", f"{x}.team.Lead", f"{x}.team.Workinghours",
                f"{y}.team" + (f".{a}" if a and it["kind"] != "team" else ""), "none"]
        if it["kind"] in ("team", "nearteam"):
            opts[4] = f"{y}.team"
        it["options"] = rotate(opts, it["set"], it["kind"], x)
        expect = {"attr": f"{x}.team.{a}", "unknown": f"{x}.team.{a}", "team": f"{x}.team"}.get(it["kind"], "none")
        if it["options"].count(expect) != 1:
            raise SystemExit(f"{it}: expected option {expect!r} not exactly once")
        it["answer"] = it["options"].index(expect)
        it["final"] = evaluate(expect)
        if it["kind"] == "attr":
            assert it["final"] == resolve(sd, known[x], a)[0]
        assert (it["final"] == "unknown") == (it["kind"] == "unknown")
        # the example uses an attribute other than the one asked
        it["example_attr"] = pick([b for b in SCHEMA if b != a], "example", it["set"], x)

    def question(it, level):
        if it["kind"] in ("attr", "unknown"):
            pool = ASK[it["attr"]][level]
        elif it["kind"] == "team":
            pool = ASK["team"][level]
        elif it["kind"] == "near":
            pool = NEAR[it["attr"]][level]
        elif it["kind"] == "nearteam":
            pool = NEAR["team"][level]
        else:
            pool = FAR[level]
        return pick(pool, level, it["kind"], it["case"]).format(x=it["case"])

    def context(it, cond):
        if cond == "bare":
            return ""
        text = NOTATION.format(e=EXAMPLE_CASE)
        if cond == "example":
            b = it["example_attr"]
            text += EXAMPLES.format(q1=ASK[b][0][0].format(x=EXAMPLE_CASE), e=EXAMPLE_CASE, a=b)
        return text

    # reverse: facts -> sentence
    rev = []
    for it in items:
        if it["kind"] != "attr":
            continue
        x, a = it["case"], it["attr"]
        t = sd.lookup(known[x], "team")
        v = it["final"]
        t2 = pick([s for s in teams if s != t], "rev", it["set"], x)
        v2 = sd.cell(team_v[t2], SCHEMA[a])
        sents = [SENTENCE[a].format(x=x, t=t, v=v), SENTENCE[a].format(x=x, t=t2, v=v),
                 SENTENCE[a].format(x=x, t=t, v=v2), SENTENCE[a].format(x=it["y"], t=t, v=v)]
        opts = rotate(sents, "rev", it["set"], x)
        rev.append(dict(set=it["set"], case=x, attr=a, team=t, value=v, options=opts, answer=opts.index(sents[0]),
                        kinds={opts.index(s): k for s, k in zip(sents, ("right", "team", "value", "case"))},
                        facts=f"{x}.team is the {t} team. {x}.team.{a} is {v}.\n"))

    counts = collections.Counter(it["kind"] for it in items)
    print(f"questions per level: {dict(counts)}; {len(items)} in all; levels {levels}; conditions {conds}")
    print(f"reverse: {len(rev)} items")
    for kind in ("attr", "team", "near", "nearteam", "far", "unknown"):
        it = next(i for i in items if i["kind"] == kind)
        print(f"  {kind:8}: " + " | ".join(question(it, lv) for lv in levels) +
              f"  -> {it['options'][it['answer']]} = {it['final']}  options {it['options']}")
    ex = next(i for i in items if i["kind"] == "attr")
    print("\nexample prompt (example condition, level 0):\n" + context(ex, "example") +
          QUESTION.format(q=question(ex, 0)) + " " + ex["options"][0])
    print("\nreverse prompt (schema):\n" + context(ex, "schema") + rev[0]["facts"] +
          QUESTION.format(q=REVERSE_Q) + " " + rev[0]["options"][0])
    if args.dry:
        print("\nNo model was run.")
        return

    import torch  # noqa: F401
    from lm import load
    from run_sd_cache import score_flat_text
    _, model, tokenize, bos = load(args.model, args.attn)
    bos = list(bos)

    def score(ctx, q, options):
        return score_flat_text(model, bos, tokenize(ctx) if ctx else [], tokenize(QUESTION.format(q=q)),
                               [tokenize(" " + o) for o in options])

    rows, t0 = [], time.time()
    for lv in levels:
        for n, it in enumerate(items):
            q = question(it, lv)
            row = dict(level=lv, set=it["set"], kind=it["kind"], case=it["case"], attr=it["attr"], text=q,
                       options=it["options"], answer=it["answer"], final=it["final"], scores={}, picked={},
                       got={})
            for c in conds:
                s = score(context(it, c), q, it["options"])
                row["scores"][c] = s
                row["picked"][c] = it["options"][int(np.argmax(s))]
                row["got"][c] = evaluate(row["picked"][c])
            rows.append(row)
            if n % 50 == 0:
                print(f"  level {lv}: {n}/{len(items)} ({time.time() - t0:.0f} s)", flush=True)
    rrows = []
    for r in rev:
        row = dict(r, scores={})
        for c in ("bare", "schema"):
            ctx = (NOTATION.format(e=EXAMPLE_CASE) if c == "schema" else "") + r["facts"]
            row["scores"][c] = score(ctx, REVERSE_Q, r["options"])
        rrows.append(row)

    d = os.path.dirname(args.out)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"model": args.model, "data": names, "levels": levels, "conditions": conds,
                   "notation": NOTATION.format(e=EXAMPLE_CASE), "rows": rows, "reverse": rrows}, fh, indent=1)
    text = report(rows, rrows, levels, conds, args)
    with open(args.out.replace(".json", "_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print("\n" + text)


def margin(v):
    v = sorted(v)
    return v[-1] - v[-2]


def report(rows, rrows, levels, conds, args):
    C = args.confident
    kinds = ("attr", "team", "unknown", "near", "nearteam", "far")
    lines = [f"SCOPEDDICTIONARY ADDRESSES 8, {args.model}; options: six expressions or none (chance 0.17); "
             f"confident = margin >= {C}",
             "  right: the expected expression; none: answered none; other: another expression",
             "  false none: none where an expression exists; false mapping: an expression where none is right",
             "  end to end: the dictionary's answer to the picked expression equals the expected answer"]
    for lv in levels:
        rs = [r for r in rows if r["level"] == lv]
        lines += ["", f"LEVEL {lv}",
                  f"  {'':>18} {'n':>4} {'right':>6} {'none':>5} {'other':>6} {'false none':>11} "
                  f"{'false mapping':>14} {'confident false':>16} {'median margin right':>20}"]
        for c in conds:
            for kind in kinds:
                k = [r for r in rs if r["kind"] == kind]
                if not k:
                    continue
                pick_i = [int(np.argmax(r["scores"][c])) for r in k]
                right = [r for r, p in zip(k, pick_i) if p == r["answer"]]
                none = sum(r["options"][p] == "none" for r, p in zip(k, pick_i))
                wrong = [(r, p) for r, p in zip(k, pick_i) if p != r["answer"]]
                fnone = sum(r["options"][p] == "none" for r, p in wrong) if kind not in EXPECTS_NONE else 0
                fmap = len(wrong) if kind in EXPECTS_NONE else 0
                conf = sum(margin(r["scores"][c]) >= C for r, p in wrong)
                med = np.median([margin(r["scores"][c]) for r in right]) if right else float("nan")
                lines.append(f"  {c + '/' + kind:>18} {len(k):4d} {len(right):6d} {none:5d} "
                             f"{len(k) - len(right) - (none if kind not in EXPECTS_NONE else 0):6d} "
                             f"{fnone:11d} {fmap:14d} {conf:16d} {med:20.2f}")
            e2e = sum(r["got"][c] == r["final"] for r in rs)
            lines.append(f"  {c + ' end to end':>18} {len(rs):4d} {e2e:6d}")
        lines += ["", f"  level {lv}: what the near questions were mapped to (fuzzy matches)"]
        for c in conds:
            mapped = collections.Counter()
            for r in rs:
                if r["kind"] == "near" and r["picked"][c] != "none":
                    parts = r["picked"][c].split(".")
                    same_case = parts[0] == r["case"]
                    target = parts[2] if len(parts) == 3 else "team"
                    mapped["counterpart attribute" if same_case and target == r["attr"] else
                           "other attribute" if same_case else "other case"] += 1
            lines.append(f"    {c:>8}: {dict(mapped)}")
    if len(levels) > 1:
        lines += ["", "LEVELS COMPARED (right / n)",
                  "  " + f"{'':>18}" + "".join(f"{'level ' + str(lv):>10}" for lv in levels)]
        for c in conds:
            for kind in kinds:
                cells = []
                for lv in levels:
                    k = [r for r in rows if r["level"] == lv and r["kind"] == kind]
                    cells.append(f"{sum(int(np.argmax(r['scores'][c])) == r['answer'] for r in k)}/{len(k)}")
                lines.append(f"  {c + '/' + kind:>18}" + "".join(f"{x:>10}" for x in cells))
    lines += ["", f"REVERSE (facts -> sentence, {len(rrows)} items, chance 0.25)"]
    for c in ("bare", "schema"):
        got = [int(np.argmax(r["scores"][c])) for r in rrows]
        wrong = collections.Counter(r["kinds"][str(g)] if str(g) in r["kinds"] else r["kinds"][g]
                                    for r, g in zip(rrows, got) if g != r["answer"])
        lines.append(f"  {c:>8}: right {sum(g == r['answer'] for r, g in zip(rrows, got))}/{len(rrows)}; "
                     f"wrong by swap {dict(wrong)}")
    lines += ["", "False mappings with margin >= confident (all levels)"]
    for r in rows:
        if r["kind"] in EXPECTS_NONE:
            for c in conds:
                p = int(np.argmax(r["scores"][c]))
                if p != r["answer"] and margin(r["scores"][c]) >= C:
                    lines.append(f"  level {r['level']} {c}: {r['text']} -> {r['options'][p]} "
                                 f"(margin {margin(r['scores'][c]):.2f})")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
