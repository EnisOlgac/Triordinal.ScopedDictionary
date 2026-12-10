"""Version 6: questions whose answer is a set of teams.

Two kinds, from each register (prose level 0):
  group  "Which teams handle cases in group G?"   (groups with 2 to --max-cases cases below; in the
         reason registers every group holds one case, so these come from the chain registers)
         exact: the teams of all cases in G's subtree (G's inherited team and every team defined
         inside G that a case below it inherits)
  path   "Which teams are named by groups that contain case X, directly or indirectly?"
         exact: every team defined on X's path, the one that applies and the ones it overrides

An answer is right only if it is exactly the set: no team missing, no team too many. Every condition
answers per team, yes or no, so a set has one decision per team (all teams of the data set):
  group  "Does the T team handle any case in group G?"
  path   "Is the T team named by a group that contains case X, directly or indirectly?"

Conditions:
  tree/struct, block/struct  the set is built outside the model from questions asked structurally:
                             group: one up question per case in G's subtree, under that case's cut
                             ("Which team handles case X?", all teams), then the union;
                             path:  the dictionary walks the defining groups (defined_at, then the
                             same from its parent, up to the top); the model reads each one's team
                             under its cut ("Which team handles the cases of group D?")
  tree/scope, block/scope    the question sees what the set needs: group: G's path to the top and G's
                             subtree; path: X's path to the top; per-team yes/no
  flat/scope                 the same text as flat text; per-team yes/no
  flat/one, flat/all         the whole register, all registers; per-team yes/no

    python run_sd_sets.py --model Qwen/Qwen2.5-0.5B
    python run_sd_sets.py --dry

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
                          normalize, score_flat_cached, score_flat_text, score_scoped)

DEFAULT_DATA = "reason_s0,reason_s1,chain_s0,chain_s1"
TEXT = {"group": ("Which teams handle cases in group {g}?", "Does the {t} team handle any case in group {g}?"),
        "path": ("Which teams are named by groups that contain case {x}, directly or indirectly?",
                 "Is the {t} team named by a group that contains case {x}, directly or indirectly?")}
UP_CASE = "Which team handles case {x}?"
UP_GROUP = "Which team handles the cases of group {g}?"


def rank(*key):
    return zlib.crc32("|".join(map(str, key)).encode())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--attn", default="eager")
    ap.add_argument("--sd", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python", "scoped_dictionary"),
                    help="folder of the ScopedDictionary Python package (default: this repository's)")
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--schemes", default="tree,block")
    ap.add_argument("--gap", type=int, default=64)
    ap.add_argument("--per-set", type=int, default=6, help="questions of each kind per data set")
    ap.add_argument("--max-cases", type=int, default=16, help="group questions: at most this many cases under G")
    ap.add_argument("--confident", type=float, default=1.0)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--out", default="results/sdsets6.json")
    args = ap.parse_args()
    schemes = [s.strip() for s in args.schemes.split(",") if s.strip()]
    sys.path.insert(0, args.sd)
    from triordinal.scoped_dictionary import ScopedDictionary
    from triordinal.scoped_dictionary.model import build_view, path

    here = os.path.dirname(os.path.abspath(__file__))
    names = [n.strip() for n in args.data.split(",") if n.strip()]
    sets = []
    for n in names:
        with open(os.path.join(here, "data", n + ".json"), encoding="utf-8") as fh:
            sets.append(normalize(json.load(fh)))

    if args.dry:
        model, bos = None, []

        def tokenize(text):
            return [sum(map(ord, w)) % 50000 for w in text.split()]
    else:
        from lm import check_custom_mask, load
        _, model, tokenize, bos = load(args.model, args.attn)
        print(f"custom-mask check: max |diff| = {check_custom_mask(model, tokenize, bos):.2e}")
    header = list(bos) + tokenize(PROMPT_HEADER)

    alone, merged, item_ids = [], ScopedDictionary(), []
    for k, data in enumerate(sets):
        sd = ScopedDictionary()
        ids = add_document(sd, data, k)
        if ids != add_document(merged, data, k):
            raise SystemExit("ids differ")
        alone.append(sd)
        item_ids.append(ids)
    name_of = [{t: i for i, t in ids.items()} for ids in item_ids]
    teams_of = [sorted({it["team"] for it in d["items"] if it["team"]}) for d in sets]

    def cut(t):
        p = path(merged, t)
        return set(p[p.index(merged.defined_at(t, "team")):])

    def defining_chain(t):
        """The groups on t's path that name a team, nearest first: the one that applies, then the
        ones it overrides."""
        return [g for g in reversed(path(merged, t)) if merged.defined_at(g, "team") == g]

    # questions
    qs = []
    for k, data in enumerate(sets):
        cases = [it["id"] for it in data["items"] if it["text"].startswith("Case ")]
        groups = [it["id"] for it in data["items"] if not it["text"].startswith("Case ")]
        cand = []
        for g in groups:
            under = [x for x in cases if merged.is_ancestor(item_ids[k][g], item_ids[k][x])]
            if 2 <= len(under) <= args.max_cases:
                exact = sorted({merged.lookup(item_ids[k][x], "team") for x in under})
                cand.append((len(exact) == 1, rank(names[k], g), g, under, exact))
        seen = set()
        for _, _, g, under, exact in sorted(cand):            # sets of 2+ teams first, then stable
            key = (tuple(under))
            if key in seen or len([q for q in qs if q["k"] == k and q["kind"] == "group"]) >= args.per_set:
                continue
            seen.add(key)
            qs.append({"k": k, "set": names[k], "kind": "group", "item": g, "cases": under, "exact": exact,
                       "text": TEXT["group"][0].format(g=g)})
        pc = []
        for x in cases:
            chain = defining_chain(item_ids[k][x])
            exact = sorted({merged.lookup(d, "team") for d in chain})
            pc.append((len(exact) == 1, rank(names[k], x), x, chain, exact))
        for _, _, x, chain, exact in sorted(pc)[:args.per_set]:
            qs.append({"k": k, "set": names[k], "kind": "path", "item": x, "chain": [name_of[k][d] for d in chain],
                       "exact": exact, "text": TEXT["path"][0].format(x=x)})
    for q in qs:
        q["n"] = len(q["exact"])
    print(f"{len(qs)} questions: " + ", ".join(
        f"{kind} {sum(q['kind'] == kind for q in qs)} (set sizes "
        f"{sorted(q['n'] for q in qs if q['kind'] == kind)})" for kind in ("group", "path")))
    for q in [q for q in qs if q["kind"] == "group"][:2] + [q for q in qs if q["kind"] == "path"][:2]:
        print(f"  {q['set']}: {q['text']} -> {q['exact']}" +
              (f" (cases {q['cases']})" if q["kind"] == "group" else f" (defining groups {q['chain']})"))

    def scope_set(q):
        t = item_ids[q["k"]][q["item"]]
        return set(path(merged, t)) | (set(merged.subtree(t)) if q["kind"] == "group" else set())

    def view_of(sd, contexts, scheme):
        tokens = [t for c in contexts for t in sd.subtree(c)]
        return build_view(sd, tokens, tokenize, header=header, separator="\n", positions=scheme, gap=args.gap)

    roots = [item_ids[k][next(it["id"] for it in d["items"] if it["parent"] is None)] for k, d in enumerate(sets)]
    views = {s: {"all": view_of(merged, roots, s), "one": [view_of(merged, [r], s) for r in roots]}
             for s in schemes}
    first = views[schemes[0]]
    if args.dry:
        for q in qs:
            sc = scope_set(q)
            for x in q.get("cases", []):
                assert cut(item_ids[q["k"]][x]) <= sc
        print(f"  scopes {min(len(scope_set(q)) for q in qs)}-{max(len(scope_set(q)) for q in qs)} segments; "
              f"merged prompt {len(first['all'].input_ids)} stand-in tokens")
        print("No model was run.")
        return

    from lm import run_segment
    _, header_layers = run_segment(model, header, range(len(header)), [], np.zeros(0, dtype=bool))
    caches, t_build = {s: {} for s in schemes}, {}
    for s in schemes:
        t0 = time.perf_counter()
        for sd, r in zip(alone, roots):
            caches[s].update(build_caches(model, view_of(sd, [r], s), header_layers))
        t_build[s] = time.perf_counter() - t0
        print(f"{s}: caches for {len(caches[s])} segments in {t_build[s]:.1f}s", flush=True)
    flat = {"all": flat_prefix(model, first["all"]), "one": [flat_prefix(model, v) for v in first["one"]]}
    yn = [tokenize(o) for o in YES_NO]

    def scoped(s, sel, text, opts):
        return score_scoped(model, header_layers, caches[s], views[s]["all"], sel,
                            tokenize(QUESTION.format(q=text)), opts)

    rows = []
    for q in qs:
        k, teams = q["k"], teams_of[q["k"]]
        team_opts = [tokenize(" " + t) for t in teams]
        row = {key: q[key] for key in ("set", "kind", "item", "exact", "n", "text")}
        row["decisions"], row["sub"] = {}, {}
        for s in schemes:
            sub = []
            if q["kind"] == "group":
                for x in q["cases"]:
                    sc = scoped(s, cut(item_ids[k][x]), UP_CASE.format(x=x), team_opts)
                    sub.append({"at": x, "scores": sc, "team": teams[int(np.argmax(sc))],
                                "exact": merged.lookup(item_ids[k][x], "team")})
            else:
                for d in q["chain"]:
                    t = item_ids[k][d]
                    sc = scoped(s, cut(t), UP_GROUP.format(g=d), team_opts)
                    sub.append({"at": d, "scores": sc, "team": teams[int(np.argmax(sc))],
                                "exact": merged.lookup(t, "team")})
            got = {x["team"] for x in sub}
            # a decision per team: (yes score, no score) with a margin from the hop answers
            row["decisions"][f"{s}/struct"] = {t: [1.0, 0.0] if t in got else [0.0, 1.0] for t in teams}
            row["sub"][s] = sub
            sel = scope_set(q)
            row["decisions"][f"{s}/scope"] = {t: scoped(s, sel, TEXT[q["kind"]][1].format(t=t, g=q["item"],
                                                                                          x=q["item"]), yn)
                                              for t in teams}
        sel = scope_set(q)
        text = [i for seg in first["all"].segments if seg.token in sel
                for i in first["all"].input_ids[seg.start:seg.start + seg.length]]
        for label in ("flat/scope", "flat/one", "flat/all"):
            row["decisions"][label] = {}
        for t in teams:
            q_ids = tokenize(QUESTION.format(q=TEXT[q["kind"]][1].format(t=t, g=q["item"], x=q["item"])))
            row["decisions"]["flat/scope"][t] = score_flat_text(model, header, text, q_ids, yn)
            row["decisions"]["flat/one"][t] = score_flat_cached(model, flat["one"][k], first["one"][k], q_ids, yn)
            row["decisions"]["flat/all"][t] = score_flat_cached(model, flat["all"], first["all"], q_ids, yn)
        rows.append(row)
        said = {c: sorted(t for t, v in d.items() if v[0] > v[1]) for c, d in row["decisions"].items()}
        print(f"  {q['set']} {q['kind']} {q['item']} exact {q['exact']}: " +
              " ".join(f"{c}:{'+'.join(v) or '-'}" for c, v in said.items()), flush=True)

    d = os.path.dirname(args.out)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"model": args.model, "data": names, "schemes": schemes, "gap": args.gap, "t_build": t_build,
                   "rows": rows}, fh, indent=1)

    # report
    C = args.confident
    keys = list(rows[0]["decisions"])
    lines = [f"STRUCTURED DICTIONARY SETS 6, {args.model}, data {', '.join(names)}, schemes {', '.join(schemes)} "
             f"(gap {args.gap}); a set is right only if it is exactly the dictionary's; confident = margin >= {C} "
             f"(struct: the hop answers' margins)"]
    for kind in ("group", "path", None):
        rs = [r for r in rows if kind is None or r["kind"] == kind]
        lines += ["", f"{'ALL' if kind is None else kind.upper()} ({len(rs)} questions, set sizes "
                      f"{sorted(r['n'] for r in rs)})",
                  f"  {'':>12} {'exact sets':>10} {'missed teams':>13} {'false teams':>12} {'confident false':>16} "
                  f"{'decisions right':>16}"]
        for key in keys:
            exact = missed = false = conf_false = right = total = 0
            for r in rs:
                dec = r["decisions"][key]
                said = {t for t, v in dec.items() if v[0] > v[1]}
                exact += said == set(r["exact"])
                missed += len(set(r["exact"]) - said)
                fs = said - set(r["exact"])
                false += len(fs)
                if key.endswith("/struct"):
                    s = key.split("/")[0]
                    conf_false += sum(1 for x in r["sub"][s] if x["team"] in fs and
                                      sorted(x["scores"])[-1] - sorted(x["scores"])[-2] >= C)
                else:
                    conf_false += sum(1 for t in fs if abs(dec[t][0] - dec[t][1]) >= C)
                right += sum((t in said) == (t in r["exact"]) for t in dec)
                total += len(dec)
            lines.append(f"  {key:>12} {exact:4d}/{len(rs):<5d} {missed:13d} {false:12d} {conf_false:16d} "
                         f"{right:9d}/{total}")
    for s in schemes:
        subs = [x for r in rows for x in r["sub"][s]]
        lines.append(f"  {s}/struct: hop answers right {sum(x['team'] == x['exact'] for x in subs)}/{len(subs)}")
    lines += ["", "Structured sets that are not exact"]
    for key in [k_ for k_ in keys if k_.endswith("/struct")]:
        for r in rows:
            said = sorted(t for t, v in r["decisions"][key].items() if v[0] > v[1])
            if said != r["exact"]:
                lines.append(f"  {key} {r['set']}: {r['text']} -> {said}; exact {r['exact']}")
    text = "\n".join(lines)
    with open(args.out.replace(".json", "_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print("\n" + text)


if __name__ == "__main__":
    main()
