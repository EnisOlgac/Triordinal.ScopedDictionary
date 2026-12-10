"""Version 7: attributes in pillar cells, addressed by dot notation (case.team.Attribute).

A team table is one more context of the dictionary (context number 4 by default): every team is an
odd v under the table's root, and its attributes are evens of v's pillar, cell 2^e v, with a fixed
schema: Location e=2, Lead e=3, Workinghours e=4 (cell 1 is the text). In the register the group
that names a team stores the team's odd in its own cell 2. A dot expression is then arithmetic:

    X.team        g = defined_at(X, "team") (the register's inheritance), v = cell(g, 2)
    X.team.Lead   the cell with the integer v << 3; decoding it gives back (v, 3)

The model reads text, so each attribute cell is rendered as a sentence in a child token of its team
("The Ember team is led by Mara Voss."), one child per attribute in schema order: the rendering of
cell 2^e v is v's child number e-2. Every token is a segment with its own cache, built apart.

Questions (from the register's questions, one attribute per case, chosen stably):
  forward  "Who leads the team that handles case X?"            options: the attribute of all teams
  confirm  "Is case X handled by a team led by V?"                pos (V exact) and near (V of a team
                                                                  overridden on X's path, or another)
  backward "Which of these cases is handled by a team led by V?"  from the down questions; options: cases
Conditions (per position scheme for the structured ones):
  resolved   the dot expression is resolved outside the model; the model sees only the attribute's
             sentence (and its team and the table's root) and the question in prose      (forward, confirm)
  hops       the model answers every hop under its own cut: "Which team handles case X?" (all teams),
             then "Who leads the T team?" for the team it answered, seeing that attribute's sentence;
             the join between the hops is done outside the model (an error in hop 1 carries on)
  cut+entry  X's cut path and the exact team's attribute sentence together; prose question
  cut+table  X's cut path and the whole team table; prose question (the model joins)
  dot        the view of cut+table, the question as a dot expression ("What is X.team.Lead?")
  flat/one   the register and the team table as flat text
  flat/all   all registers and the team table as flat text

    python run_sd_attr.py --model Qwen/Qwen2.5-0.5B
    python run_sd_attr.py --dry

Needs run_sd_cache.py (version 5) in the same folder, and triordinal-dtree.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib

import numpy as np

from run_sd_cache import (PROMPT_HEADER, QUESTION, YES_NO, add_document, build_caches, flat_prefix,
                          normalize, score_flat_cached, score_full, score_scoped)

DEFAULT_DATA = "reason_s0,reason_s1,chain_s0,chain_s1"
REG_TEAM_CELL = 2                                       # the register's link: cell 2 holds the team's odd
SCHEMA = {"Location": 2, "Lead": 3, "Workinghours": 4}  # the team table's attributes: name -> e
VALUES = {"Location": ["Hamburg", "Leipzig", "Bremen", "Kassel", "Freiburg", "Rostock"],
          "Lead": ["Mara Voss", "Jonas Keller", "Ilse Brandt", "Tomas Ruiz", "Nadia Okafor", "Pavel Lindqvist"],
          "Workinghours": ["06:00 to 14:00", "07:00 to 15:00", "08:00 to 16:00", "09:00 to 17:00",
                           "10:00 to 18:00", "14:00 to 22:00"]}
TABLE_TEXT = ("Team table of the fictional company Orsund. Each team is listed with its location, "
              "its lead and its working hours.")
TEXT = {  # per attribute: rendering, forward, hop 2, confirm, hop 2 confirm, backward
    "Location": ("The {t} team is based in {v}.", "Where is the team that handles case {x} based?",
                 "Where is the {t} team based?", "Is case {x} handled by a team based in {v}?",
                 "Is the {t} team based in {v}?", "Which of these cases is handled by a team based in {v}?"),
    "Lead": ("The {t} team is led by {v}.", "Who leads the team that handles case {x}?",
             "Who leads the {t} team?", "Is case {x} handled by a team led by {v}?",
             "Is the {t} team led by {v}?", "Which of these cases is handled by a team led by {v}?"),
    "Workinghours": ("The {t} team works from {v}.", "What are the working hours of the team that handles case {x}?",
                     "What are the working hours of the {t} team?",
                     "Is case {x} handled by a team that works from {v}?", "Does the {t} team work from {v}?",
                     "Which of these cases is handled by a team that works from {v}?")}
DOT = ("What is {x}.team.{a}?", "Is {x}.team.{a} equal to {v}?",
       "For which of these cases X is X.team.{a} equal to {v}?")
UP = "Which team handles case {x}?"


def pick(options, *key):
    return options[zlib.crc32("|".join(map(str, key)).encode()) % len(options)]


def add_table(sd, number, teams):
    """The team table as context ``number``: root, one token per team, one rendering child per
    attribute; values in the team's pillar cells. Returns ({team: v}, {(v, e): rendering token})."""
    root = sd.open_context(number)
    sd.set_cell(root, 1, TABLE_TEXT)
    team_v, render = {}, {}
    for i, t in enumerate(teams):
        v = sd.add(root)
        sd.set_cell(v, 1, f"Team {t}.")
        team_v[t] = v
        for a, e in SCHEMA.items():
            value = VALUES[a][(i + 2 * e) % len(teams)]      # a fixed assignment, all values distinct
            sd.set_cell(v, e, value)
            c = sd.add(v)
            sd.set_cell(c, 1, TEXT[a][0].format(t=t, v=value))
            render[(v, e)] = c
        assert sd.children(v) == [render[(v, e)] for e in sorted(SCHEMA.values())]
    return root, team_v, render


def link(sd, data, ids, team_v):
    """The register's groups that name a team store the team's odd in cell 2."""
    for it in data["items"]:
        if it["team"]:
            sd.set_cell(ids[it["id"]], REG_TEAM_CELL, team_v[it["team"]])


def resolve(sd, x, attr):
    """x.team.attr by arithmetic: the defining group's cell 2 gives v, the attribute is at v << e."""
    g = sd.defined_at(x, "team")
    v = sd.cell(g, REG_TEAM_CELL)
    n = v << SCHEMA[attr]
    assert (n >> ((n & -n).bit_length() - 1), (n & -n).bit_length() - 1) == (v, SCHEMA[attr])
    return sd[n], v, n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--attn", default="eager")
    ap.add_argument("--sd", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python", "scoped_dictionary"),
                    help="folder of the ScopedDictionary Python package (default: this repository's)")
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--schemes", default="block,tree")
    ap.add_argument("--gap", type=int, default=64)
    ap.add_argument("--check", type=int, default=1, help="exactness checks per data set (first scheme)")
    ap.add_argument("--confident", type=float, default=1.0)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--out", default="results/sdattr7.json")
    args = ap.parse_args()
    schemes = [s.strip() for s in args.schemes.split(",") if s.strip()]
    sys.path.insert(0, args.sd)
    from triordinal.scoped_dictionary import ScopedDictionary
    from triordinal.scoped_dictionary.model import HEADER, build_view, path

    here = os.path.dirname(os.path.abspath(__file__))
    names = [n.strip() for n in args.data.split(",") if n.strip()]
    sets = []
    for n in names:
        with open(os.path.join(here, "data", n + ".json"), encoding="utf-8") as fh:
            sets.append(normalize(json.load(fh)))
    teams = sorted({it["team"] for d in sets for it in d["items"] if it["team"]})
    T_NUM = len(sets)                                     # the table's context number

    if args.dry:
        model, bos, TOL = None, [], 1e-3

        def tokenize(text):
            return [sum(map(ord, w)) % 50000 for w in text.split()]
    else:
        from lm import TOL, check_custom_mask, load
        _, model, tokenize, bos = load(args.model, args.attn)
        print(f"custom-mask check: max |diff| = {check_custom_mask(model, tokenize, bos):.2e}")
    header = list(bos) + tokenize(PROMPT_HEADER)

    # dictionaries: each register alone, the table alone, and all together (equal ids by context number)
    merged = ScopedDictionary()
    table_root, team_v, render = add_table(merged, T_NUM, teams)
    table_alone = ScopedDictionary()
    if add_table(table_alone, T_NUM, teams) != (table_root, team_v, render):
        raise SystemExit("table ids differ")
    alone, item_ids = [table_alone], []
    for k, data in enumerate(sets):
        sd = ScopedDictionary()
        ids = add_document(sd, data, k)
        if ids != add_document(merged, data, k):
            raise SystemExit("register ids differ")
        link(sd, data, ids, team_v)
        link(merged, data, ids, team_v)
        alone.append(sd)
        item_ids.append(ids)
    v_team = {v: t for t, v in team_v.items()}
    values_of = {a: [merged.cell(team_v[t], e) for t in teams] for a, e in SCHEMA.items()}
    print(f"team table: context {T_NUM} = {table_root}; teams " +
          ", ".join(f"{t} {v}" for t, v in team_v.items()))
    t0 = teams[0]
    print(f"  e.g. {t0}.Lead = cell {team_v[t0] << SCHEMA['Lead']} = {merged[team_v[t0] << SCHEMA['Lead']]!r}")

    def cut(k, x):
        t = item_ids[k][x]
        p = path(merged, t)
        return set(p[p.index(merged.defined_at(t, "team")):])

    def entry(v, attr):
        return set(path(merged, render[(v, SCHEMA[attr])]))

    table = set(merged.subtree(table_root))

    def view_of(sd, contexts, scheme):
        tokens = [t for c in contexts for t in sd.subtree(c)]
        return build_view(sd, tokens, tokenize, header=header, separator="\n", positions=scheme, gap=args.gap)

    regs = [ids[next(it["id"] for it in data["items"] if it["parent"] is None)]
            for ids, data in zip(item_ids, sets)]                   # the registers' roots, by number
    assert table_root not in regs and len(set(regs)) == len(sets)
    views = {s: {"all": view_of(merged, regs + [table_root], s),
                 "one": [view_of(merged, [c, table_root], s) for c in regs]} for s in schemes}
    first = views[schemes[0]]

    # questions
    forward, confirm, backward = [], [], []
    for k, data in enumerate(sets):
        for qi, q in enumerate(data["questions"]):
            if q.get("type", "up") == "up":
                x = q["case"]
                a = pick(list(SCHEMA), "attr", names[k], x)
                value, v, n = resolve(merged, item_ids[k][x], a)
                assert merged.lookup(item_ids[k][x], "team") == v_team[v]
                forward.append({"k": k, "set": names[k], "q": qi, "hops": q.get("hops"), "case": x, "attr": a,
                                "team": v_team[v], "v": v, "cell": n, "options": values_of[a],
                                "answer": values_of[a].index(value),
                                "text": TEXT[a][1].format(x=x), "dot": DOT[0].format(x=x, a=a)})
                p = path(merged, item_ids[k][x])
                d = merged.defined_at(item_ids[k][x], "team")
                above = [merged.lookup(g, "team") for g in reversed(p[:p.index(d)])
                         if merged.defined_at(g, "team") == g]
                above = [t for t in above if t != v_team[v]]
                near_team = above[0] if above else pick([t for t in teams if t != v_team[v]], "near", x)
                for claim, t in (("pos", v_team[v]), ("near", near_team)):
                    cv = merged.cell(team_v[t], SCHEMA[a])
                    confirm.append({"k": k, "set": names[k], "q": qi, "hops": q.get("hops"), "case": x, "attr": a,
                                    "team": v_team[v], "v": v, "claim": claim, "claim_team": t, "value": cv,
                                    "near_kind": ("overridden" if above else "other") if claim == "near" else None,
                                    "expect": 0 if claim == "pos" else 1,
                                    "text": TEXT[a][3].format(x=x, v=cv), "dot": DOT[1].format(x=x, a=a, v=cv)})
            else:
                X = q["options"][q["answer"]]
                a = pick(list(SCHEMA), "attr", names[k], "down", qi)
                value, v, n = resolve(merged, item_ids[k][X], a)
                got = [resolve(merged, item_ids[k][o], a)[0] for o in q["options"]]
                if got.count(value) != 1:
                    raise SystemExit("a backward question has no single right case")
                backward.append({"k": k, "set": names[k], "q": qi, "hops": q.get("hops"), "attr": a, "value": value,
                                 "options": q["options"], "answer": q["answer"],
                                 "text": TEXT[a][5].format(v=value), "dot": DOT[2].format(a=a, v=value)})
    print(f"questions: forward {len(forward)}, confirm {len(confirm)} "
          f"(near overridden {sum(c['near_kind'] == 'overridden' for c in confirm)}), backward {len(backward)}")
    print("  " + " | ".join([forward[0]["text"], forward[0]["dot"], confirm[1]["text"], backward[0]["text"]]))
    if args.dry:
        tv = first["all"].with_tail([1, 2, 3], sees=cut(0, forward[0]["case"]) | table)
        print(f"  registers {regs}, table {table_root}; views: all {len(first['all'].input_ids)} stand-in tokens, "
              f"one {[len(v.input_ids) for v in first['one']]}, tail at position "
              f"{tv.positions[tv.tail_start]}; every answer agrees with the dictionary's resolution")
        print("No model was run.")
        return

    from lm import run_segment
    _, header_layers = run_segment(model, header, range(len(header)), [], np.zeros(0, dtype=bool))
    caches, t_build = {s: {} for s in schemes}, {}
    for s in schemes:
        t0 = time.perf_counter()
        for sd in alone:
            caches[s].update(build_caches(model, view_of(sd, [sd.contexts[0]], s), header_layers))
        t_build[s] = time.perf_counter() - t0
        print(f"{s}: caches for {len(caches[s])} segments, built apart in {t_build[s]:.1f}s", flush=True)
    t0 = time.perf_counter()
    flat = {"all": flat_prefix(model, first["all"]), "one": [flat_prefix(model, v) for v in first["one"]]}
    print(f"flat prefixes in {time.perf_counter() - t0:.1f}s", flush=True)

    def scoped(s, sel, text, opts):
        return score_scoped(model, header_layers, caches[s], views[s]["all"], sel,
                            tokenize(QUESTION.format(q=text)), opts)

    def flats(k, text, opts):
        q_ids = tokenize(QUESTION.format(q=text))
        return {"flat/one": score_flat_cached(model, flat["one"][k], first["one"][k], q_ids, opts),
                "flat/all": score_flat_cached(model, flat["all"], first["all"], q_ids, opts)}

    team_opts = [tokenize(" " + t) for t in teams]
    yn = [tokenize(o) for o in YES_NO]

    def hop1(s, k, x):
        sc = scoped(s, cut(k, x), UP.format(x=x), team_opts)
        return sc, teams[int(np.argmax(sc))]

    checks, checked = [], set()
    out = {"forward": [], "confirm": [], "backward": []}

    for f in forward:
        k, a = f["k"], f["attr"]
        opts = [tokenize(" " + o) for o in f["options"]]
        row = {key: f[key] for key in ("set", "q", "hops", "case", "attr", "team", "cell", "options", "answer",
                                       "text")}
        row["scores"], row["hop1"] = {}, {}
        for s in schemes:
            row["scores"][f"{s}/resolved"] = scoped(s, entry(f["v"], a), f["text"], opts)
            h1, t1 = hop1(s, k, f["case"])
            row["hop1"][s] = {"scores": h1, "team": t1}
            row["scores"][f"{s}/hops"] = scoped(s, entry(team_v[t1], a), TEXT[a][2].format(t=t1), opts)
            row["scores"][f"{s}/cut+entry"] = scoped(s, cut(k, f["case"]) | entry(f["v"], a), f["text"], opts)
            sel = cut(k, f["case"]) | table
            row["scores"][f"{s}/cut+table"] = scoped(s, sel, f["text"], opts)
            row["scores"][f"{s}/dot"] = scoped(s, sel, f["dot"], opts)
            if s == schemes[0] and k not in checked and args.check:
                checked.add(k)
                t1_ = time.perf_counter()
                full = score_full(model, views[s]["one"][k], tokenize(QUESTION.format(q=f["text"])), opts, HEADER,
                                  structured=True, sees=sel)
                cached = row["scores"][f"{s}/cut+table"]
                checks.append({"set": f["set"], "q": f["q"], "diff": max(abs(x - y) for x, y in zip(full, cached)),
                               "same_pick": int(np.argmax(full)) == int(np.argmax(cached)),
                               "t_full": time.perf_counter() - t1_, "tokens": len(views[s]["one"][k].input_ids)})
        row["scores"].update(flats(k, f["text"], opts))
        out["forward"].append(row)
        print(f"  forward {f['set']} q{f['q']} {f['case']}.team.{a} = {f['options'][f['answer']]}: " +
              " ".join(f"{key}:{int(np.argmax(v))}" for key, v in row["scores"].items()), flush=True)

    for c in confirm:
        k, a = c["k"], c["attr"]
        row = {key: c[key] for key in ("set", "q", "hops", "case", "attr", "team", "claim", "claim_team", "value",
                                       "near_kind", "expect", "text")}
        row["scores"], row["hop1"] = {}, {}
        for s in schemes:
            row["scores"][f"{s}/resolved"] = scoped(s, entry(c["v"], a), c["text"], yn)
            h1, t1 = hop1(s, k, c["case"])
            row["hop1"][s] = {"scores": h1, "team": t1}
            row["scores"][f"{s}/hops"] = scoped(s, entry(team_v[t1], a), TEXT[a][4].format(t=t1, v=c["value"]), yn)
            row["scores"][f"{s}/cut+entry"] = scoped(s, cut(k, c["case"]) | entry(c["v"], a), c["text"], yn)
            sel = cut(k, c["case"]) | table
            row["scores"][f"{s}/cut+table"] = scoped(s, sel, c["text"], yn)
            row["scores"][f"{s}/dot"] = scoped(s, sel, c["dot"], yn)
        row["scores"].update(flats(k, c["text"], yn))
        out["confirm"].append(row)
        print(f"  confirm {c['set']} q{c['q']} {c['claim']} (expect {'yn'[c['expect']]}): " +
              " ".join(f"{key}:{'yn'[int(np.argmax(v))]}" for key, v in row["scores"].items()), flush=True)

    for b in backward:
        k, a = b["k"], b["attr"]
        opts = [tokenize(" " + o) for o in b["options"]]
        vopts = [tokenize(" " + o) for o in values_of[a]]
        row = {key: b[key] for key in ("set", "q", "hops", "attr", "value", "options", "answer", "text")}
        row["scores"], row["sub"] = {}, {}
        both = set().union(*(cut(k, x) for x in b["options"]))
        for s in schemes:
            vec, sub = [], []
            for x in b["options"]:
                h1, t1 = hop1(s, k, x)
                h2 = scoped(s, entry(team_v[t1], a), TEXT[a][2].format(t=t1), vopts)
                i = values_of[a].index(b["value"])
                vec.append(h2[i] - max(y for j, y in enumerate(h2) if j != i))
                sub.append({"case": x, "team": t1, "exact_team": merged.lookup(item_ids[k][x], "team"),
                            "value": values_of[a][int(np.argmax(h2))]})
            row["scores"][f"{s}/hops"] = vec
            row["sub"][s] = sub
            row["scores"][f"{s}/cuts+table"] = scoped(s, both | table, b["text"], opts)
            row["scores"][f"{s}/dot"] = scoped(s, both | table, b["dot"], opts)
        row["scores"].update(flats(k, b["text"], opts))
        out["backward"].append(row)
        print(f"  backward {b['set']} q{b['q']} (answer {b['answer']}): " +
              " ".join(f"{key}:{int(np.argmax(v))}" for key, v in row["scores"].items()), flush=True)

    d = os.path.dirname(args.out)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"model": args.model, "data": names, "schemes": schemes, "gap": args.gap, "schema": SCHEMA,
                   "teams": team_v, "t_build": t_build, "checks": checks, **out}, fh, indent=1)

    # report
    C = args.confident

    def ok(r, key):
        return int(np.argmax(r["scores"][key])) == (r["answer"] if "answer" in r else r["expect"])

    def margin(v):
        v = sorted(v)
        return v[-1] - v[-2]

    lines = [f"STRUCTURED DICTIONARY ATTRIBUTES 7, {args.model}, data {', '.join(names)}, team table context "
             f"{T_NUM}, schemes {', '.join(schemes)} (gap {args.gap}); confident = margin >= {C}", "",
             "Exactness (cut+table: full pass over register and table against caches built apart)"]
    if checks:
        worst = max(c["diff"] for c in checks)
        lines.append(f"  {len(checks)} checks, max |difference| {worst:.2e} ({'PASS' if worst <= TOL else 'FAIL'}), "
                     f"same pick {sum(c['same_pick'] for c in checks)}/{len(checks)}")
    for kind, rows, chance in (("forward", out["forward"], 1 / len(teams)), ("confirm", out["confirm"], 0.5),
                               ("backward", out["backward"], 0.25)):
        keys = list(rows[0]["scores"])
        lines += ["", f"{kind.upper()} ({len(rows)} questions, chance {chance:.2f})",
                  f"  {'':>16} {'right':>6} {'acc':>6} {'median margin right':>20} {'wrong':>7} "
                  f"{'confident wrong':>16} {'wrong max margin':>17}" +
                  ("   pos/near right   answers yes" if kind == "confirm" else "")]
        for key in keys:
            right = [margin(r["scores"][key]) for r in rows if ok(r, key)]
            wrong = [margin(r["scores"][key]) for r in rows if not ok(r, key)]
            extra = ""
            if kind == "confirm":
                pos = [r for r in rows if r["claim"] == "pos"]
                neg = [r for r in rows if r["claim"] != "pos"]
                extra = (f"   {sum(ok(r, key) for r in pos):3d}/{len(pos)} {sum(ok(r, key) for r in neg):3d}/{len(neg)}"
                         f"   {sum(int(np.argmax(r['scores'][key])) == 0 for r in rows):5d}/{len(rows)}")
            lines.append(f"  {key:>16} {len(right):6d} {len(right) / len(rows):6.2f} "
                         f"{(np.median(right) if right else float('nan')):20.2f} "
                         f"{(np.median(wrong) if wrong else float('nan')):7.2f} {sum(m >= C for m in wrong):16d} "
                         f"{(max(wrong) if wrong else float('nan')):17.2f}" + extra)
        if kind in ("forward", "confirm"):
            for s in schemes:
                h = [r["hop1"][s]["team"] == r["team"] for r in rows]
                lines.append(f"  {s}/hops: hop 1 (team) right {sum(h)}/{len(rows)}")
        else:
            for s in schemes:
                subs = [x for r in rows for x in r["sub"][s]]
                lines.append(f"  {s}/hops: hop 1 (team) right {sum(x['team'] == x['exact_team'] for x in subs)}"
                             f"/{len(subs)}")
        for s in schemes:
            for key in (f"{s}/hops", f"{s}/resolved"):
                if key not in keys:
                    continue
                wrong = [r for r in rows if not ok(r, key)]
                for r in wrong[:30]:
                    got = int(np.argmax(r["scores"][key]))
                    shown = r["options"][got] if "options" in r else ("Yes" if got == 0 else "No")
                    lines.append(f"    {key} wrong: {r['set']} q{r['q']}: {r['text']} -> {shown}"
                                 + (f" (hop 1: {r['hop1'][s]['team']}, exact team {r['team']})"
                                    if "hop1" in r and key.endswith("/hops") else ""))
    text = "\n".join(lines)
    with open(args.out.replace(".json", "_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print("\n" + text)


if __name__ == "__main__":
    main()
