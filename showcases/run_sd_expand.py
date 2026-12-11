"""ScopedDictionary run 10: expanding the scope from inner to outer (proof of concept).

Questions whose answer is not in their first scope, or nowhere. The team table of run 7 gets
attributes that teams share (a site and a region) and two that only some teams have (an escalation
contact, a safety officer). The questions: "Who is the escalation contact for case X?" and "Who is
the safety officer for case X?" The rule, by alternatives from inner to outer: the team's own, or
else one of a team at the same site, or else one of a team in the same region.

The scope grows by "or": S0 = {the case's team}; S1 = S0 or the teams at the same site; S2 = S1 or
the teams in the same region. The overlay (attribute value -> teams sharing it) is an index built
from the pillar cells. The data are set up so that the first scope holding a person holds exactly
one; for safety officers, the teams of region North have none anywhere: the answer there is that
none exists, which may be concluded only after the outermost scope.

Each scope contains the one before, so nothing is recomputed while it grows: the bindings made so far
stay (the case's team), and on the model's side every token's keys and values are computed once, in
its own context, and reused by id (they depend only on the token's ancestry). A step adds the new
teams' cached tokens to the view; only the question and the options are processed again. A flat
prompt cannot do this: the new teams fall between the old ones in reading order, and everything
after them is processed again. The report counts both, in tokens.

Conditions (every selection also holds the case's cut path in its register, so the model can tell
which team handles the case, as in run 7's cut+entry):
  expand      the dictionary walks S0, S1, S2 and stops at the first scope where the cell exists (a
              structural signal); the model reads that scope. If no scope has the cell, the
              dictionary answers that none exists, without the model
  expand+cut  as expand, but the view is cut to what the structure has bound: the case's cut path,
              the table's root, the holding team and the one sentence of the cell that holds the
              person. The model reads the binding, not the scope
  steps       the model is asked at S0, then S1, then S2, with "none" as an option, from the cached
              tokens; it stops at its first answer that is not none. Each none is recorded with the
              scope it holds for; none after S2 is the final answer "none exists"
  steps-flat  the same steps as fresh flat text, for the token count and as a baseline
  first       S0 only
  all         the case's cut path and the whole table, with the rule in the table's header

Options: the contacts, the safety officer, the six team leads and none. Scoring as in runs 3 to 9:
mean log-probability of the option's tokens. Exactness: for the first question of each register, the
cached scores of the S2 selection against a full pass with the interface's mask.

    python run_sd_expand.py
    python run_sd_expand.py --dry
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time

import numpy as np

from run_sd_cache import (PROMPT_HEADER, QUESTION, add_document, build_caches, normalize, score_flat_text,
                          score_full, score_scoped)
from run_sd_attr import REG_TEAM_CELL, SCHEMA, TEXT, VALUES, link

DEFAULT_DATA = "reason_s0,reason_s1,chain_s0,chain_s1"
SITE, REGION, CONTACT, SAFETY = 5, 6, 7, 8          # pillar cells of a team, after run 7's 2, 3, 4
SITES = {"Cobalt": "Atrium", "Ember": "Atrium", "Harbor": "Beacon", "Juniper": "Beacon",
         "Lantern": "Citadel", "Quill": "Citadel"}
REGIONS = {"Atrium": "North", "Beacon": "South", "Citadel": "South"}
PERSONS = {CONTACT: {"Cobalt": "Greta Holm", "Juniper": "Ravi Nair"},   # only some teams have one
           SAFETY: {"Harbor": "Lena Brook"}}                            # none at all in region North
KINDS = {"contact": CONTACT, "safety": SAFETY}
TABLE_TEXT = ("Team table of the fictional company Orsund. Each team is listed with its location, its lead, "
              "its working hours, its site and region, and its escalation contact and safety officer if it has "
              "them. Rule: if a team has no escalation contact or no safety officer, the one of a team at the same "
              "site stands in; if no team at that site has one, the one of a team in the same region stands in.")
RENDER = {SITE: "The {t} team is at site {v}.", REGION: "The {t} team belongs to region {v}.",
          CONTACT: "The escalation contact of the {t} team is {v}.",
          SAFETY: "The safety officer of the {t} team is {v}."}
ASK = {"contact": "Who is the escalation contact for case {x}?",
       "safety": "Who is the safety officer for case {x}?"}
CONDITIONS = ("expand", "expand+cut", "steps", "steps-flat", "first", "all")
STRUCTURE = "none (decided by the structure)"


def add_table(sd, number, teams):
    """The team table as context ``number``: one token per team, the attributes in its pillar cells,
    one rendering child per attribute it has. Returns (root, {team: v}, {v: [rendering tokens]})."""
    root = sd.open_context(number)
    sd.set_cell(root, 1, TABLE_TEXT)
    team_v, render = {}, {}
    for i, t in enumerate(teams):
        v = sd.add(root, {1: f"Team {t}."})
        team_v[t] = v
        cells = {e: VALUES[a][(i + 2 * e) % len(teams)] for a, e in SCHEMA.items()}
        cells[SITE] = SITES[t]
        cells[REGION] = REGIONS[SITES[t]]
        for e, who in PERSONS.items():
            if t in who:
                cells[e] = who[t]
        render[v] = []
        for e, value in sorted(cells.items()):
            sd.set_cell(v, e, value)
            name = next((a for a, x in SCHEMA.items() if x == e), None)
            text = TEXT[name][0].format(t=t, v=value) if name else RENDER[e].format(t=t, v=value)
            render[v].append(sd.add(v, {1: text}))
    return root, team_v, render


def overlay(sd, team_v):
    """The shared attributes as an index: (cell, value) -> the teams that share it."""
    index = collections.defaultdict(set)
    for v in team_v.values():
        for e in (SITE, REGION):
            index[(e, sd.cell(v, e))].add(v)
    return index


def chain(sd, index, v):
    """S0, S1, S2 for team v: each scope is the one before or the teams sharing the next attribute."""
    s0 = {v}
    s1 = s0 | index[(SITE, sd.cell(v, SITE))]
    s2 = s1 | index[(REGION, sd.cell(v, REGION))]
    return [s0, s1, s2]


def holders(sd, scope, e):
    """The persons in a scope: the teams whose cell e (the integer v << e) exists."""
    return sorted(sd[v << e] for v in scope if (v << e) in sd.cells(v))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--attn", default="eager")
    ap.add_argument("--sd", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python", "scoped_dictionary"),
                    help="folder of the ScopedDictionary Python package (default: this repository's)")
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--scheme", default="block", choices=("block", "tree"))
    ap.add_argument("--gap", type=int, default=64)
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--check", type=int, default=1, help="exactness checks per register (0: none)")
    ap.add_argument("--confident", type=float, default=1.0)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--out", default="results/sdexpand10.json")
    args = ap.parse_args()
    conds = [c.strip() for c in args.conditions.split(",") if c.strip()]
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
    assert set(teams) == set(SITES)
    T_NUM = len(sets)

    if args.dry:
        model, bos, TOL = None, [], 1e-3

        def tokenize(text):
            return [sum(map(ord, w)) % 50000 for w in text.split()]
    else:
        from lm import TOL, check_custom_mask, load
        _, model, tokenize, bos = load(args.model, args.attn)
        print(f"custom-mask check: max |diff| = {check_custom_mask(model, tokenize, bos):.2e}")
    bos = list(bos)
    header = bos + tokenize(PROMPT_HEADER)

    # dictionaries: each context alone (where the caches are built) and all together (equal ids)
    merged = ScopedDictionary()
    table, team_v, render = add_table(merged, T_NUM, teams)
    table_alone = ScopedDictionary()
    if add_table(table_alone, T_NUM, teams) != (table, team_v, render):
        raise SystemExit("table ids differ")
    alone, item_ids, regs = [table_alone], [], []
    for k, data in enumerate(sets):
        sd = ScopedDictionary()
        ids = add_document(sd, data, k)
        if ids != add_document(merged, data, k):
            raise SystemExit("register ids differ")
        link(sd, data, ids, team_v)
        link(merged, data, ids, team_v)
        alone.append(sd)
        item_ids.append(ids)
        regs.append(ids[next(it["id"] for it in data["items"] if it["parent"] is None)])
    v_team = {v: t for t, v in team_v.items()}
    index = overlay(merged, team_v)

    def view_of(sd, contexts):
        tokens = [t for c in contexts for t in sd.subtree(c)]
        return build_view(sd, tokens, tokenize, header=header, separator="\n", positions=args.scheme, gap=args.gap)

    view_all = view_of(merged, regs + [table])
    view_one = [view_of(merged, [c, table]) for c in regs]
    seg_len = {s.token: s.length for s in view_all.segments}

    def cut(x):
        p = path(merged, x)
        return set(p[p.index(merged.defined_at(x, "team")):])

    def scope_tokens(scope):
        out = {table}
        for v in scope:
            out |= {v, *render[v]}
        return out

    def flat_text(sel):
        return PROMPT_HEADER + "".join(merged.cell(t, 1) + "\n" for t in merged.reading_order() if t in sel)

    persons = sorted({p for who in PERSONS.values() for p in who.values()})
    options = persons + sorted(merged.cell(v, SCHEMA["Lead"]) for v in team_v.values()) + ["none"]
    NONE = options.index("none")
    items = []
    for kind, e in KINDS.items():
        for k, data in enumerate(sets):
            for q in data["questions"]:
                if q.get("type", "up") != "up":
                    continue
                x = item_ids[k][q["case"]]
                v = merged.cell(merged.defined_at(x, "team"), REG_TEAM_CELL)
                scopes = chain(merged, index, v)
                found = [holders(merged, s, e) for s in scopes]
                level = next((i for i, f in enumerate(found) if f), None)
                if level is not None:
                    assert len(found[level]) == 1, (kind, v_team[v], found)   # determined by the first scope
                expected = found[level][0] if level is not None else "none"
                sels = [cut(x) | scope_tokens(s) for s in scopes]
                bound = None                                    # the binding: holding team and its sentence
                if level is not None:
                    h = next(u for u in sorted(scopes[level]) if (u << e) in merged.cells(u))
                    line = RENDER[e].format(t=v_team[h], v=merged[h << e])
                    bound = cut(x) | {table, h} | {t for t in render[h] if merged.cell(t, 1) == line}
                    assert len(bound) == len(cut(x)) + 3, (v_team[h], line)
                items.append(dict(kind=kind, k=k, set=names[k], case=q["case"], team=v_team[v], level=level,
                                  expected=expected, sels=sels, bound=bound, all=cut(x) | scope_tokens(team_v.values()),
                                  text=ASK[kind].format(x=q["case"]),
                                  scope_teams=[[v_team[u] for u in sorted(s)] for s in scopes]))

    # what the steps cost, in tokens (the same for the model run)
    for it in items:
        q = len(tokenize(QUESTION.format(q=it["text"])))
        view = [sum(seg_len[t] for t in sel) for sel in it["sels"]]
        it["cost"] = dict(view=view, added=[view[0], view[1] - view[0], view[2] - view[1]], question=q,
                          flat=[len(tokenize(flat_text(sel))) + q for sel in it["sels"]])
    by = collections.Counter((it["kind"], it["level"]) for it in items)
    print(f"{len(items)} questions; options {options}")
    print("answer first appears at level (None = nowhere): " +
          ", ".join(f"{kind} {lv}: {n}" for (kind, lv), n in sorted(by.items(), key=lambda kv: (kv[0][0], str(kv[0][1])))))
    c = [it["cost"] for it in items]
    print(f"tokens per question, scopes S0/S1/S2{' (dry: stand-in tokens)' if args.dry else ''}: in view "
          f"{np.mean([x['view'] for x in c], axis=0).round(0)}, added by the step "
          f"{np.mean([x['added'] for x in c], axis=0).round(0)}, question {np.mean([x['question'] for x in c]):.0f}; "
          f"flat, processed again at each step {np.mean([x['flat'] for x in c], axis=0).round(0)}")
    ex = next(it for it in items if it["kind"] == "safety" and it["level"] is None)
    print(f"\nexample without an answer: {ex['text']} (team {ex['team']}; scopes {ex['scope_teams']}); S2 as flat text:")
    print(flat_text(ex["sels"][2]) + QUESTION.format(q=ex["text"]) + " none")
    ex = next(it for it in items if it["kind"] == "safety" and it["level"] == 2)
    print(f"\nexample of expand+cut: {ex['text']} (team {ex['team']}; the person first in scope {ex['level']}), as flat text:")
    print(flat_text(ex["bound"]) + QUESTION.format(q=ex["text"]) + " " + ex["expected"])
    if args.dry:
        print("\nNo model was run.")
        return

    from lm import run_segment
    _, header_layers = run_segment(model, header, range(len(header)), [], np.zeros(0, dtype=bool))
    t0 = time.perf_counter()
    caches = {}
    for sd in alone:
        caches.update(build_caches(model, view_of(sd, [sd.contexts[0]]), header_layers))
    t_build = time.perf_counter() - t0
    print(f"caches for {len(caches)} segments, built once, apart, in {t_build:.1f}s", flush=True)
    opt_ids = [tokenize(" " + o) for o in options]

    def struct(sel, text):
        return score_scoped(model, header_layers, caches, view_all, sel, tokenize(QUESTION.format(q=text)), opt_ids)

    def flat(sel, text):
        return score_flat_text(model, bos, tokenize(flat_text(sel)), tokenize(QUESTION.format(q=text)), opt_ids)

    def walk(score, it):
        steps = []
        for i, sel in enumerate(it["sels"]):
            s = score(sel, it["text"])
            g = int(np.argmax(s))
            steps.append({"scope": i, "got": options[g], "scores": s})
            if g != NONE:
                break
        return steps

    rows, checks, checked, t0 = [], [], set(), time.time()
    for n, it in enumerate(items):
        row = {key: it[key] for key in ("kind", "set", "case", "team", "level", "expected", "text", "scope_teams",
                                        "cost")}
        row["scores"], row["got"] = {}, {}
        if "expand" in conds:
            if it["level"] is None:
                row["got"]["expand"] = STRUCTURE
            else:
                s = struct(it["sels"][it["level"]], it["text"])
                row["scores"]["expand"], row["got"]["expand"] = s, options[int(np.argmax(s))]
        if "expand+cut" in conds:
            if it["level"] is None:
                row["got"]["expand+cut"] = STRUCTURE
            else:
                s = struct(it["bound"], it["text"])
                row["scores"]["expand+cut"], row["got"]["expand+cut"] = s, options[int(np.argmax(s))]
        for c, score in (("steps", struct), ("steps-flat", flat)):
            if c in conds:
                steps = walk(score, it)
                row[c] = steps
                row["got"][c] = steps[-1]["got"]
        if "first" in conds:
            s = struct(it["sels"][0], it["text"])
            row["scores"]["first"], row["got"]["first"] = s, options[int(np.argmax(s))]
        if "all" in conds:
            s = struct(it["all"], it["text"])
            row["scores"]["all"], row["got"]["all"] = s, options[int(np.argmax(s))]
        if args.check and it["k"] not in checked:
            checked.add(it["k"])
            q_ids = tokenize(QUESTION.format(q=it["text"]))
            full = score_full(model, view_one[it["k"]], q_ids, opt_ids, HEADER, structured=True, sees=it["sels"][2])
            cached = struct(it["sels"][2], it["text"])
            checks.append({"set": it["set"], "case": it["case"],
                           "diff": max(abs(a - b) for a, b in zip(full, cached)),
                           "same_pick": int(np.argmax(full)) == int(np.argmax(cached))})
        rows.append(row)
        if n % 10 == 0:
            print(f"  {n}/{len(items)} ({time.time() - t0:.0f} s)", flush=True)

    d = os.path.dirname(args.out)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"model": args.model, "data": names, "scheme": args.scheme, "options": options,
                   "conditions": conds, "t_build": t_build, "checks": checks, "rows": rows}, fh, indent=1)
    text = report(rows, checks, options, conds, args, TOL)
    with open(args.out.replace(".json", "_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print("\n" + text)


def margin(v):
    v = sorted(v)
    return v[-1] - v[-2]


def report(rows, checks, options, conds, args, TOL):
    C = args.confident
    lv_name = {0: "own team", 1: "site", 2: "region", None: "nowhere"}
    lines = [f"SCOPEDDICTIONARY EXPANSION 10, {args.model}, {args.scheme} positions; {len(rows)} questions; "
             f"{len(options)} options (persons, leads, none); confident = margin >= {C}",
             "  level: the scope where the answer first appears (0 own team, 1 site, 2 region; nowhere: none exists)",
             "  first: the right answer is none unless the team has its own",
             "  expand, nowhere: answered by the structure (no scope has the cell), without the model",
             "  expand+cut: the view cut to the binding (case path, holding team, the sentence of its cell)"]
    if checks:
        worst = max(c["diff"] for c in checks)
        lines.append(f"  exactness: {len(checks)} checks, max |cached - full| = {worst:.1e} "
                     f"({'PASS' if worst <= TOL else 'FAIL'}), same pick {sum(c['same_pick'] for c in checks)}/{len(checks)}")
    for kind in ("contact", "safety"):
        rs = [r for r in rows if r["kind"] == kind]
        levels = sorted({r["level"] for r in rs}, key=lambda x: (x is None, x if x is not None else 0))
        lines += ["", f"{kind.upper()} ({len(rs)} questions: " +
                  ", ".join(f"{lv_name[lv]} {sum(r['level'] == lv for r in rs)}" for lv in levels) + ")"]
        for c in conds:
            def want(r):
                if c == "first":
                    return r["expected"] if r["level"] == 0 else "none"
                if c in ("expand", "expand+cut") and r["level"] is None:
                    return STRUCTURE
                return r["expected"]
            right = [r for r in rs if r["got"][c] == want(r)]
            per = ", ".join(f"{lv_name[lv]} {sum(r['level'] == lv for r in right)}/{sum(r['level'] == lv for r in rs)}"
                            for lv in levels)
            lines.append(f"  {c:<11}: right {len(right)}/{len(rs)} ({per})")
            if c in ("steps", "steps-flat"):
                early = sum(r["level"] is not None and r[c][-1]["scope"] < r["level"] and r[c][-1]["got"] != "none"
                            for r in rs)
                revised = sum(r["level"] is not None and r["level"] > 0 and r["got"][c] == r["expected"] for r in rs)
                invented = sum(r["level"] is None and r["got"][c] != "none" for r in rs)
                lost = sum(r["level"] is not None and r["got"][c] == "none" for r in rs)
                lines.append(f"{'':15}answered before its scope held the person {early}; none at an inner scope, "
                             f"then right {revised}; a person named where none exists {invented}; "
                             f"none to the end although one exists {lost}")
            else:
                wrong = [r for r in rs if r["got"][c] != want(r) and c in r["scores"]]
                conf = sum(margin(r["scores"][c]) >= C for r in wrong)
                lines.append(f"{'':15}confident wrong {conf}; wrong answers "
                             f"{dict(collections.Counter(r['got'][c] for r in wrong).most_common(4))}")
    cs = [r["cost"] for r in rows]
    view = np.mean([x["view"] for x in cs], axis=0)
    added = np.mean([x["added"] for x in cs], axis=0)
    q = np.mean([x["question"] for x in cs])
    flat = np.mean([x["flat"] for x in cs], axis=0)
    lines += ["", "TOKENS PER STEP (means over all questions; S0 / S1 / S2)",
              f"  structured: in view {view.round(0)}; added by the step {added.round(0)} (cached, computed once for "
              f"all questions); processed for the step: the question, {q:.0f}, plus each option",
              f"  flat: processed again at each step {flat.round(0)} plus each option"]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
