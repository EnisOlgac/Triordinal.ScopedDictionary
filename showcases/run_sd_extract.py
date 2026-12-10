"""ScopedDictionary run 9: from prose to structure (the model as builder of the dictionary).

The model reads the register's notes and fills in, for every item, the two slots the dictionary
needs: the group that directly contains it, and (for groups) the team the note names for it. The
answers are put together into a register again, compared with the generator's truth, and the up
questions of the data are answered from the rebuilt register by the rule (outside the model). So
every extraction error is counted twice: as an error in the structure, and by what it costs.

Every question can be decided from the note it is about: one note at a time.

Notes, per wording level:
  0  the data's own notes ("Group E4J is part of group T8M. Its cases go to the Harbor team.")
  1  the paraphrases of run 5
  2  notes that mention more than the item and its group: the group's own group ("Group M6J is found
     in group E4J; group E4J itself belongs to group T8M."), and, for half of the items that name no
     team, the team named higher up ("Group E4J above it names the Harbor team."). The answer to the
     team question is then none: the note names a team, but not for this item.

Questions (the same wording at every level; the header says that the answer is none when the notes
do not give it):
  parent  "Which group directly contains group E4J?"   options: the true group (none for the top
          group), three or four other groups of the register (its group's group, the nearest group
          above that names a team, a child, a sibling, by preference), none
  team    "Which team is named for group E4J itself?"  options: the six teams and none (groups only).
          Picking the team the group inherits from above, where the note names none, is counted apart:
          it is the right team for the group's cases, but not what the note says about the group.

Conditions:
  note    the note alone
  window  the note with the two notes before and the two after it in reading order

Rebuilt register: for each level and condition the model's parent and team answers per item. An
up question's case is answered by walking up the model's parents to the first group with a model
team (a walk that runs into none, a missing item or a cycle gives no answer).

Scoring as in runs 3 to 8: mean log-probability of the option's tokens, plain causal text.

    python run_sd_extract.py
    python run_sd_extract.py --dry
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

from run_sd_cache import NOTE, QUESTION, TOP, add_document, normalize, pick, rephrase

DEFAULT_DATA = "reason_s0,reason_s1,chain_s0,chain_s1"
HEADER = ("Notes from the group register of the fictional company Orsund follow. A group contains groups "
          "or cases, and a group may name the team that handles its cases. If the notes do not give the "
          "answer, the answer is none.\n")
PARENT_Q = "Which group directly contains {k} {a}?"
TEAM_Q = "Which team is named for group {a} itself?"
CONDITIONS = ("note", "window")
WINDOW = 2

# level 2
TOP_2 = ["Group {a} is the top group of the register.", "At the top of the register stands group {a}."]
MEMBER_2 = ["{K} {a} sits in group {b}, which in turn is part of group {c}.",
            "{K} {a} is found in group {b}; group {b} itself belongs to group {c}."]
MEMBER_2_TOP = ["{K} {a} sits in group {b}, the top group of the register."]
TEAM_2 = ["Group {a} hands its cases to the {t} team.", "The {t} team takes the cases of group {a}."]
FOREIGN_2 = "Group {d} above it names the {t} team."


def rank(*key):
    return zlib.crc32("|".join(map(str, key)).encode())


def rotate(options, *key):
    r = rank("order", *key) % len(options)
    return options[r:] + options[:r]


def facts(data):
    """Per item: kind, parent (None for the top group), own team (None if it names none)."""
    out = {}
    for it in data["items"]:
        m, top = NOTE.match(it["text"]), TOP.match(it["text"])
        if top:
            out[top.group(1)] = dict(kind="Group", parent=None, team=it["team"])
        else:
            out[m.group(2)] = dict(kind=m.group(1), parent=m.group(3), team=it["team"])
    return out


def defining_above(f, a):
    """The nearest group strictly above a that names a team, and its team."""
    p = f[a]["parent"]
    while p is not None:
        if f[p]["team"]:
            return p, f[p]["team"]
        p = f[p]["parent"]
    return None, None


def level2(data, name):
    f = facts(data)
    texts = {}
    for a, x in f.items():
        b = x["parent"]
        if b is None:
            text = pick(TOP_2, 2, name, a).format(a=a)
        else:
            c = f[b]["parent"]
            pool = MEMBER_2 if c else MEMBER_2_TOP
            text = pick(pool, 2, name, a).format(K=x["kind"], a=a, b=b, c=c)
        if x["team"]:
            text += " " + pick(TEAM_2, 2, name, a, "t").format(a=a, t=x["team"])
        else:
            d, td = defining_above(f, a)
            if d and pick([0, 1], 2, name, a, "foreign"):
                text += " " + FOREIGN_2.format(d=d, t=td)
        texts[a] = text
    return texts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--attn", default="eager")
    ap.add_argument("--sd", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python", "scoped_dictionary"),
                    help="folder of the ScopedDictionary Python package (default: this repository's)")
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--levels", default="0,1,2")
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--confident", type=float, default=1.0)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--out", default="results/sdextract9.json")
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

    regs = []
    for k, (name, data) in enumerate(zip(names, sets)):
        f = facts(data)
        sd = ScopedDictionary()
        ids = add_document(sd, data, k)
        inv = {t: x for x, t in ids.items()}
        order = [inv[t] for t in sd.reading_order() if t in inv]
        assert sorted(order) == sorted(f)
        # the rule, from the dictionary: every up question's answer by lookup
        up = [q["case"] for q in data["questions"] if q.get("type", "up") == "up"]
        exact = {x: sd.lookup(ids[x], "team") for x in up}
        item_of = [(NOTE.match(i["text"]) or TOP.match(i["text"])).group(2 if NOTE.match(i["text"]) else 1)
                   for i in data["items"]]
        text = {lv: (dict(zip(item_of, (i["text"] for i in rephrase(data, lv)["items"]))) if lv < 2
                     else level2(data, name)) for lv in levels}
        groups = [a for a in order if f[a]["kind"] == "Group"]
        qs = []
        for a in order:
            x = f[a]
            prefs = []
            if x["parent"] and f[x["parent"]]["parent"]:
                prefs.append(f[x["parent"]]["parent"])
            d, _ = defining_above(f, a)
            if d:
                prefs.append(d)
            kids = [c for c in order if f[c]["parent"] == a and f[c]["kind"] == "Group"]
            prefs += kids[:1]
            sibs = [c for c in groups if x["parent"] and f[c]["parent"] == x["parent"] and c != a]
            prefs += sibs[:1]
            prefs += sorted(groups, key=lambda g: rank("fill", name, a, g))
            need = 3 if x["parent"] else 4
            distract = []
            for g in prefs:
                if g not in distract and g != a and g != x["parent"] and len(distract) < need:
                    distract.append(g)
            opts = rotate(([x["parent"]] if x["parent"] else []) + distract + ["none"], name, a, "parent")
            qs.append(dict(item=a, slot="parent", q=PARENT_Q.format(k=x["kind"].lower(), a=a), options=opts,
                           answer=opts.index(x["parent"] or "none"),
                           above=f[x["parent"]]["parent"] if x["parent"] else None))
            if x["kind"] == "Group":
                opts = rotate(teams + ["none"], name, a, "team")
                qs.append(dict(item=a, slot="team", q=TEAM_Q.format(a=a), options=opts,
                               answer=opts.index(x["team"] or "none"),
                               foreign=defining_above(f, a)[1] if not x["team"] else None))
        regs.append(dict(name=name, facts=f, order=order, text=text, qs=qs, up=up, exact=exact))

    def context(reg, a, lv, cond):
        if cond == "note":
            return HEADER + reg["text"][lv][a] + "\n"
        i = reg["order"].index(a)
        part = reg["order"][max(0, i - WINDOW): i + WINDOW + 1]
        return HEADER + "".join(reg["text"][lv][b] + "\n" for b in part)

    def walk(parent, team, x):
        seen, cur = set(), parent.get(x)
        while cur and cur != "none" and cur not in seen:
            seen.add(cur)
            if team.get(cur) and team[cur] != "none":
                return team[cur]
            cur = parent.get(cur)
        return None

    # the truth rebuilt must give the dictionary's answers
    for reg in regs:
        par = {a: x["parent"] for a, x in reg["facts"].items()}
        tm = {a: x["team"] for a, x in reg["facts"].items()}
        assert all(walk(par, tm, x) == reg["exact"][x] for x in reg["up"]), reg["name"]

    n_par = sum(q["slot"] == "parent" for r in regs for q in r["qs"])
    n_team = sum(q["slot"] == "team" for r in regs for q in r["qs"])
    n_none = sum(q["slot"] == "team" and q["options"][q["answer"]] == "none" for r in regs for q in r["qs"])
    n_foreign = {lv: sum(" above it names " in t for r in regs for t in r["text"][lv].values()) for lv in levels}
    print(f"per level and condition: {n_par} parent questions, {n_team} team questions "
          f"({n_none} with answer none); team named higher up in the note itself: {n_foreign}; "
          f"{sum(len(r['up']) for r in regs)} up questions answered from the rebuilt registers")
    reg = regs[2]
    for a in ("E4J", "M6J") if "E4J" in reg["facts"] else reg["order"][3:5]:
        for lv in levels:
            print(f"  level {lv}: {reg['text'][lv][a]}")
    q = next(q for q in reg["qs"] if q["slot"] == "team" and " above it names " in reg["text"][levels[-1]][q["item"]])
    a = q["item"]
    print("\nexample prompt (window, level 2):\n" + context(reg, a, levels[-1], "window") +
          QUESTION.format(q=q["q"]) + " " + q["options"][0] + f"\n  options {q['options']}, "
          f"right {q['options'][q['answer']]}")
    qp = next(x for x in reg["qs"] if x["item"] == a and x["slot"] == "parent")
    print(f"  parent question: {qp['q']} options {qp['options']}, right {qp['options'][qp['answer']]}")
    if args.dry:
        print("\nNo model was run.")
        return

    from lm import load
    from run_sd_cache import score_flat_text
    _, model, tokenize, bos = load(args.model, args.attn)
    bos = list(bos)

    rows, rebuilt, t0 = [], [], time.time()
    for lv in levels:
        for cond in conds:
            for reg in regs:
                parent, team = {}, {}
                for n, q in enumerate(reg["qs"]):
                    s = score_flat_text(model, bos, tokenize(context(reg, q["item"], lv, cond)),
                                        tokenize(QUESTION.format(q=q["q"])), [tokenize(" " + o) for o in q["options"]])
                    got = q["options"][int(np.argmax(s))]
                    (parent if q["slot"] == "parent" else team)[q["item"]] = got
                    rows.append(dict(level=lv, cond=cond, set=reg["name"], item=q["item"], slot=q["slot"],
                                     text=q["q"], options=q["options"], answer=q["answer"],
                                     foreign=q.get("foreign"), above=q.get("above"), scores=s, got=got))
                answers = {x: walk(parent, team, x) for x in reg["up"]}
                rebuilt.append(dict(level=lv, cond=cond, set=reg["name"], parent=parent, team=team,
                                    answers=answers, exact=reg["exact"]))
                print(f"  level {lv} {cond} {reg['name']} ({time.time() - t0:.0f} s)", flush=True)

    d = os.path.dirname(args.out)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"model": args.model, "data": names, "levels": levels, "conditions": conds, "header": HEADER,
                   "notes": {r["name"]: {str(lv): r["text"][lv] for lv in levels} for r in regs},
                   "rows": rows, "rebuilt": rebuilt}, fh, indent=1)
    text = report(rows, rebuilt, levels, conds, args)
    with open(args.out.replace(".json", "_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print("\n" + text)


def margin(v):
    v = sorted(v)
    return v[-1] - v[-2]


def report(rows, rebuilt, levels, conds, args):
    C = args.confident
    lines = [f"SCOPEDDICTIONARY EXTRACTION 9, {args.model}; confident = margin >= {C}",
             "  parent: right; false none (none for an item that has a group); another group; of those, the",
             "          group's own group (one step too far up)",
             "  team: right; invented (a team where the note names none for the group); of those, the team the",
             "        group inherits (the nearest team above; at level 2 half of the notes name it); missed (none",
             "        where the note names one); swapped (another team)",
             "  up answers: the data's up questions answered by the rule from the rebuilt register"]
    for lv in levels:
        lines += ["", f"LEVEL {lv}"]
        for cond in conds:
            rs = [r for r in rows if r["level"] == lv and r["cond"] == cond]
            par = [r for r in rs if r["slot"] == "parent"]
            tm = [r for r in rs if r["slot"] == "team"]
            p_ok = [r for r in par if r["got"] == r["options"][r["answer"]]]
            p_none = [r for r in par if r["got"] == "none" and r not in p_ok]
            p_wrong = [r for r in par if r not in p_ok]
            t_ok = [r for r in tm if r["got"] == r["options"][r["answer"]]]
            exp = lambda r: r["options"][r["answer"]]
            invented = [r for r in tm if exp(r) == "none" and r["got"] != "none"]
            copied = [r for r in invented if r["got"] == r["foreign"]]
            missed = [r for r in tm if exp(r) != "none" and r["got"] == "none"]
            swapped = [r for r in tm if exp(r) != "none" and r["got"] not in ("none", exp(r))]
            conf_inv = sum(margin(r["scores"]) >= C for r in invented)
            conf_par = sum(margin(r["scores"]) >= C for r in p_wrong)
            rb = [b for b in rebuilt if b["level"] == lv and b["cond"] == cond]
            up_ok = sum(b["answers"][x] == b["exact"][x] for b in rb for x in b["exact"])
            up_none = sum(b["answers"][x] is None for b in rb for x in b["exact"])
            up_n = sum(len(b["exact"]) for b in rb)
            lines += [f"  {cond}:",
                      f"    parent {len(p_ok)}/{len(par)} right; false none {len(p_none)}; another group "
                      f"{len(p_wrong) - len(p_none)} (its group's group "
                      f"{sum(r['got'] == r['above'] for r in p_wrong if r['above'])}); confident wrong {conf_par}",
                      f"    team   {len(t_ok)}/{len(tm)} right; invented {len(invented)} (the inherited team "
                      f"{len(copied)}, confident {conf_inv}); missed {len(missed)}; swapped {len(swapped)}",
                      f"    up answers from the rebuilt register {up_ok}/{up_n}; no answer {up_none}"]
    lines += ["", "Invented teams with margin >= confident (first 40)"]
    n = 0
    for r in rows:
        if r["slot"] == "team" and r["options"][r["answer"]] == "none" and r["got"] != "none" \
                and margin(r["scores"]) >= C and n < 40:
            lines.append(f"  level {r['level']} {r['cond']} {r['set']} {r['item']}: {r['got']} "
                         f"(margin {margin(r['scores']):.2f}{', the inherited team' if r['got'] == r['foreign'] else ''})")
            n += 1
    return "\n".join(lines)


if __name__ == "__main__":
    main()
