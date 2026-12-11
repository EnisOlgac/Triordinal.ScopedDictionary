"""ScopedDictionary run 11: filling the blanks of a template by a navigated walk (proof of concept).

The data, the questions and the model of run 10. Each question becomes a template with blanks:

    For case X and role k (escalation contact or safety officer):
      ?T   the team that handles X                  up: X's ancestry to the group that names the team
      ?H   the team whose person stands in for T    down: ring by ring (own team, site, region),
                                                    a navigated search in the team table
      ?P   the person of H in role k                read by the model from the binding
      ?S   the site of H                            read by the model from the binding

Policy (the default; the order is the user's choice): bindings first, from inner to outer. ?T binds
first; ?H is searched with ?T bound, one ring at a time, never searching a team twice; ?P and ?S are
read only once ?H is bound, each from its own small view. If no ring holds the role, ?P and ?S are
"none", decided by the structure. Every move is recorded, so each answer comes with its derivation.

The moves:
  up     from X to the group that defines the team: a walk up the ancestry, not a search; its cost
         is the number of steps
  down   in the team table, the navigated search enters a team's block only if the team belongs to
         the new ring and has the role's cell; every other block is skipped whole. Visited vertices
         are counted, against a blind walk over the whole table
  read   the model scores the options on a view cut to the binding: X's cut path, the table's root,
         H and the one sentence of H that holds the answer

The model's readings are compared with the same questions on the scope where H was found (all its
teams and all their sentences), as in run 10's expand. With DTree 3.2.0 or later the search is the
tree's own (tree.search); otherwise an equivalent walk over the dictionary's children (same visits).

    python run_sd_walk.py
    python run_sd_walk.py --dry
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time

import numpy as np

from run_sd_cache import QUESTION, PROMPT_HEADER, add_document, build_caches, normalize, score_scoped
from run_sd_attr import REG_TEAM_CELL, link
from run_sd_expand import (ASK, KINDS, PERSONS, REGION, RENDER, SITE, SITES, add_table, chain, overlay)

DEFAULT_DATA = "reason_s0,reason_s1,chain_s0,chain_s1"
ASK_SITE = {"contact": "At which site is the team of the escalation contact for case {x}?",
            "safety": "At which site is the team of the safety officer for case {x}?"}
SITE_OPTIONS = sorted(set(SITES.values())) + ["none"]
STRUCTURE = "none (decided by the structure)"


def navigated(sd, start, holds, accept):
    """The navigated search from start: yields the tokens where accept is true, entering a token's
    block only if holds is true; returns the number of visited tokens through the list it yields
    last. Uses DTree's search where the installed DTree has it."""
    visited = [0]

    def h(t):
        visited[0] += 1
        return holds(t)

    tree = sd._tree
    if hasattr(tree, "search"):
        found = [int(n) for n in tree.search(str(start), holds=lambda x: h(int(x.name)),
                                             accept=lambda x: accept(int(x.name)))]
    else:
        found, stack = [], [start]
        while stack:
            t = stack.pop()
            if not h(t):
                continue
            if accept(t):
                found.append(t)
            stack.extend(reversed(sd.children(t)))
    return found, visited[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--attn", default="eager")
    ap.add_argument("--sd", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python", "scoped_dictionary"))
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--scheme", default="block", choices=("block", "tree"))
    ap.add_argument("--gap", type=int, default=64)
    ap.add_argument("--confident", type=float, default=1.0)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--out", default="results/sdwalk11.json")
    args = ap.parse_args()
    sys.path.insert(0, args.sd)
    from triordinal.scoped_dictionary import ScopedDictionary
    from triordinal.scoped_dictionary.model import build_view, path
    import triordinal.dtree as dtree_pkg

    here = os.path.dirname(os.path.abspath(__file__))
    names = [n.strip() for n in args.data.split(",") if n.strip()]
    sets = []
    for n in names:
        with open(os.path.join(here, "data", n + ".json"), encoding="utf-8") as fh:
            sets.append(normalize(json.load(fh)))
    teams = sorted({it["team"] for d in sets for it in d["items"] if it["team"]})
    T_NUM = len(sets)

    if args.dry:
        model, bos = None, []

        def tokenize(text):
            return [sum(map(ord, w)) % 50000 for w in text.split()]
    else:
        from lm import TOL, check_custom_mask, load
        _, model, tokenize, bos = load(args.model, args.attn)
        print(f"custom-mask check: max |diff| = {check_custom_mask(model, tokenize, bos):.2e}")
    bos = list(bos)
    header = bos + tokenize(PROMPT_HEADER)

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
    walker = "DTree's search" if hasattr(merged._tree, "search") else "the dictionary's children (DTree < 3.2.0)"
    print(f"triordinal-dtree {dtree_pkg.__version__}: the navigated search uses {walker}")

    def view_of(sd, contexts):
        tokens = [t for c in contexts for t in sd.subtree(c)]
        return build_view(sd, tokens, tokenize, header=header, separator="\n", positions=args.scheme, gap=args.gap)

    view_all = view_of(merged, regs + [table])
    seg_len = {s.token: s.length for s in view_all.segments}
    blind = len(merged.subtree(table))

    def sentence(h, e):
        """The token under team h whose text renders its cell e (found in h's block)."""
        line = RENDER[e].format(t=v_team[h], v=merged[h << e])
        return next(t for t in merged.children(h) if merged.cell(t, 1) == line)

    def scope_tokens(scope):
        out = {table}
        for v in scope:
            out |= {v, *render[v]}
        return out

    persons = sorted({p for who in PERSONS.values() for p in who.values()})
    leads = sorted({merged.cell(v, 3) for v in team_v.values()})
    P_OPTIONS = persons + leads + ["none"]

    items = []
    for kind, e in KINDS.items():
        for k, data in enumerate(sets):
            for q in data["questions"]:
                if q.get("type", "up") != "up":
                    continue
                x = item_ids[k][q["case"]]
                moves = []
                # ?T: up the ancestry to the group that names the team
                g = merged.defined_at(x, "team")
                p = path(merged, x)
                steps = len(p) - 1 - p.index(g)
                T = merged.cell(g, REG_TEAM_CELL)
                cut = set(p[p.index(g):])
                moves.append({"move": "up", "from": q["case"], "steps": steps, "binds": {"T": v_team[T]}})
                # ?H: ring by ring, a navigated search in the table
                scopes = chain(merged, index, T)
                seen, H, level, visited_all = set(), None, None, 0
                for r, s in enumerate(scopes):
                    ring = s - seen
                    if not ring:
                        moves.append({"move": "down", "ring": r, "teams": [], "visited": 0, "found": None})
                        continue
                    found, visited = navigated(
                        merged, table,
                        holds=lambda t, ring=ring: t == table or (t in ring and (t << e) in merged.cells(t)),
                        accept=lambda t, ring=ring: t in ring)
                    visited_all += visited
                    seen |= ring
                    moves.append({"move": "down", "ring": r, "teams": sorted(v_team[t] for t in ring),
                                  "visited": visited, "found": v_team[found[0]] if found else None})
                    if found:
                        assert len(found) == 1
                        H, level = found[0], r
                        break
                expected_p = merged[H << e] if H is not None else "none"
                expected_s = merged[H << SITE] if H is not None else "none"
                bound_p = bound_s = scope_view = None
                if H is not None:
                    moves.append({"move": "bind", "binds": {"H": v_team[H]}})
                    base = cut | {table, H}
                    bound_p = base | {sentence(H, e)}
                    bound_s = base | {sentence(H, SITE)}
                    scope_view = cut | scope_tokens(scopes[level])
                items.append(dict(kind=kind, k=k, set=names[k], case=q["case"], team=v_team[T], level=level,
                                  holder=v_team[H] if H is not None else None, expected_p=expected_p,
                                  expected_s=expected_s, moves=moves, visited=visited_all, blind=blind,
                                  steps_up=steps, bound_p=bound_p, bound_s=bound_s, scope=scope_view,
                                  text_p=ASK[kind].format(x=q["case"]), text_s=ASK_SITE[kind].format(x=q["case"])))

    by = collections.Counter((it["kind"], it["level"]) for it in items)
    print(f"{len(items)} questions; holder found at ring (None = nowhere): " +
          ", ".join(f"{kind} {lv}: {n}" for (kind, lv), n in sorted(by.items(), key=lambda kv: (kv[0][0], str(kv[0][1])))))
    print(f"navigated search: mean {np.mean([it['visited'] for it in items]):.1f} vertices visited in the table, "
          f"blind walk {blind}; up: mean {np.mean([it['steps_up'] for it in items]):.1f} steps")
    ex = next(it for it in items if it["kind"] == "safety" and it["level"] == 2)
    print(f"\nexample: {ex['text_s']} (team {ex['team']}); moves:")
    for m in ex["moves"]:
        print("  ", m)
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
    p_ids = [tokenize(" " + o) for o in P_OPTIONS]
    s_ids = [tokenize(" " + o) for o in SITE_OPTIONS]

    def score(sel, text, ids):
        return score_scoped(model, header_layers, caches, view_all, sel, tokenize(QUESTION.format(q=text)), ids)

    rows, t0 = [], time.time()
    for n, it in enumerate(items):
        row = {key: it[key] for key in ("kind", "set", "case", "team", "level", "holder", "expected_p", "expected_s",
                                        "moves", "visited", "blind", "steps_up")}
        row["got"], row["scores"], row["tokens"] = {}, {}, {}
        if it["holder"] is None:
            for c in ("P bound", "S bound", "P scope", "S scope"):
                row["got"][c] = STRUCTURE
        else:
            for c, sel, text, ids, opts in (("P bound", it["bound_p"], it["text_p"], p_ids, P_OPTIONS),
                                            ("S bound", it["bound_s"], it["text_s"], s_ids, SITE_OPTIONS),
                                            ("P scope", it["scope"], it["text_p"], p_ids, P_OPTIONS),
                                            ("S scope", it["scope"], it["text_s"], s_ids, SITE_OPTIONS)):
                s = score(sel, text, ids)
                row["scores"][c] = s
                row["got"][c] = opts[int(np.argmax(s))]
                row["tokens"][c] = int(sum(seg_len[t] for t in sel))
            row["moves"] = it["moves"] + [{"move": "read", "blank": b, "answer": row["got"][f"{b} bound"]}
                                          for b in ("P", "S")]
        rows.append(row)
        if n % 10 == 0:
            print(f"  {n}/{len(items)} ({time.time() - t0:.0f} s)", flush=True)

    d = os.path.dirname(args.out)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"model": args.model, "data": names, "scheme": args.scheme, "dtree": dtree_pkg.__version__,
                   "walker": walker, "p_options": P_OPTIONS, "s_options": SITE_OPTIONS, "t_build": t_build,
                   "rows": rows}, fh, indent=1)
    text = report(rows, args, walker, dtree_pkg.__version__)
    with open(args.out.replace(".json", "_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print("\n" + text)


def margin(v):
    v = sorted(v)
    return v[-1] - v[-2]


def report(rows, args, walker, version):
    lv = {0: "own team", 1: "site", 2: "region", None: "nowhere"}
    lines = [f"SCOPEDDICTIONARY WALK 11, {args.model}, {args.scheme} positions; {len(rows)} questions; "
             f"triordinal-dtree {version} (search: {walker})",
             "  template per question: ?T (team of the case, up), ?H (holding team, down, ring by ring), "
             "?P (person, read), ?S (site of ?H, read)",
             "  bound: the view cut to the binding (case path, table root, ?H, the one sentence); "
             "scope: the ring's whole scope, as run 10's expand",
             "  nowhere: ?P and ?S none, decided by the structure without the model"]
    for kind in ("contact", "safety"):
        rs = [r for r in rows if r["kind"] == kind]
        levels = sorted({r["level"] for r in rs}, key=lambda x: (x is None, x if x is not None else 0))
        lines += ["", f"{kind.upper()} ({len(rs)} questions: " +
                  ", ".join(f"{lv[l]} {sum(r['level'] == l for r in rs)}" for l in levels) + ")"]
        for c in ("P bound", "P scope", "S bound", "S scope"):
            def want(r):
                if r["level"] is None:
                    return STRUCTURE
                return r["expected_p"] if c.startswith("P") else r["expected_s"]
            right = [r for r in rs if r["got"][c] == want(r)]
            per = ", ".join(f"{lv[l]} {sum(r['level'] == l for r in right)}/{sum(r['level'] == l for r in rs)}"
                            for l in levels)
            wrong = [r for r in rs if r["got"][c] != want(r)]
            ms = [margin(r["scores"][c]) for r in rs if c in r["scores"]]
            toks = [r["tokens"][c] for r in rs if c in r["tokens"]]
            lines.append(f"  {c:<8}: right {len(right)}/{len(rs)} ({per}); "
                         f"wrong {dict(collections.Counter(r['got'][c] for r in wrong).most_common(3))}")
            if ms:
                lines.append(f"{'':12}margin min {min(ms):.2f}, median {np.median(ms):.2f}; "
                             f"tokens in view, mean {np.mean(toks):.0f}")
        all_right = sum(all(r["got"][c] == (STRUCTURE if r["level"] is None else
                                           (r["expected_p"] if c[0] == "P" else r["expected_s"]))
                            for c in ("P bound", "S bound")) for r in rs)
        lines.append(f"  template filled right (?P and ?S, bound): {all_right}/{len(rs)}")
    lines += ["", "MOVES (means over all questions)",
              f"  up: {np.mean([r['steps_up'] for r in rows]):.1f} steps from the case to the group that names the team",
              f"  down: {np.mean([r['visited'] for r in rows]):.1f} vertices visited by the navigated search "
              f"(all rings), blind walk over the table {rows[0]['blind']}",
              f"  rings searched: " + ", ".join(
                  f"{n} {c}" for n, c in sorted(collections.Counter(
                      sum(m['move'] == 'down' for m in r['moves']) for r in rows).items()))]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
