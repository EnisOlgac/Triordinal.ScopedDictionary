"""Structured context from ScopedDictionary: caches built apart, reused in merged contexts.

Version 3: the question sees only its scope (the dictionary selects, the model reads).
Version 4: down questions asked structurally (tree/struct, block/struct), and how far each
condition's answers can be trusted (margins).
Version 5: the same structure in other words (--prose), and confirmation questions answered
yes or no (--tasks confirm).

Every data set (a context tree with questions) is built twice:
  - alone, in a dictionary of its own, as context number k;
  - together with all others, in one merged dictionary, again as context number k.
Context numbers give equal ids in both, so a segment's cache can be stored under its id.

1. Caches. For each position scheme, every segment is processed once, in the dictionaries alone,
   under the model interface's rule (it sees the header, its ancestors and itself), and its keys
   and values are stored under its id. Nothing is computed for the merged dictionary.
2. Exactness (spot checks, first prose level only). For the first --check questions of every data
   set, a full pass must give the scores of the caches built apart.
3. Selection questions (--tasks select). Conditions per question:
     tree/scope, block/scope  the question sees only the header and its scope: the paths of the
                              question's scope items up to the top (ScopedDictionary's path)
     tree/cut, block/cut      the same, each path cut at the nearest group that names a team (the
                              dictionary's defined_at): exactly one team in view per scope item
     flat/one, flat/all       the same tokens as flat text (plain causal attention, consecutive
                              positions), the whole document or all documents; from a prefix cache
     flat/scope               the scope's text alone as flat text (the selection without structure)
     tree/struct, block/struct
                              every question asked structurally. An up question is its cut condition.
                              A down question becomes one up question per option under that option's
                              cut, with all teams as options; the case whose answer is T is chosen
4. Confirmation questions (--tasks confirm), for every up question's case X with exact team T,
   answered " Yes" or " No" in the conditions cut, scope and flat:
     pos    "Does the T team handle case X?"                    expected yes
     near   the same with a team defined on X's path above the defining group (overridden), or,
            if there is none, a wrong option of the question  expected no
     other  the same with another wrong option of the question  expected no
5. Prose levels (--prose 0,1). Level 0 is the data's own wording. Level 1 says the same in other
   words: every note, the rule in the header and every question get a paraphrase, chosen per item
   (stable), including word orders that name the containing group first ("Group B contains case X")
   and the team before the group. The structure and the ids are identical at both levels.

Position schemes (ScopedDictionary's model interface):
  tree   a segment starts right after its nearest selected ancestor's span (siblings share a start)
  block  as tree, plus --gap times the segment's block index j from its id (siblings start apart)

    python run_sd_cache.py --model Qwen/Qwen2.5-0.5B
    python run_sd_cache.py --dry          # everything except the model (no torch needed)

Needs triordinal-dtree (pip install triordinal-dtree).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
import time
import zlib

import numpy as np

QUESTION = "Question: {q}\nAnswer:"
PROMPT_HEADER = "Reference notes from several sources follow; each source is self-contained.\n"
DEFAULT_DATA = "reason_s0,reason_s1,chain_s0,chain_s1"
YES_NO = (" Yes", " No")


# ---------------------------------------------------------------- wording (prose levels)

NOTE = re.compile(r"^(Group|Case) (\w+) is part of group (\w+)\.(?: Its cases go to the (\w+) team\.)?$")
TOP = re.compile(r"^Group (\w+) is the top group\.(?: Its cases go to the (\w+) team\.)?$")
UP_Q = re.compile(r"^Which team handles case (\w+)\?$")
DOWN_Q = re.compile(r"^Which of these cases does the (\w+) team handle\?$")

# level 1: each list is chosen from per item; {k} kind (group/case), {K} Kind, {a} the item, {b} its group
MEMBER = ["{K} {a} belongs to group {b}.",
          "Group {b} contains {k} {a}.",
          "{K} {a} falls under group {b}.",
          "Within group {b} sits {k} {a}."]
TEAM_PRONOUN = ["The {t} team handles its cases.",
                "Cases in it are handled by the {t} team.",
                "Responsibility for its cases lies with the {t} team."]
TEAM_NAMED = ["The {t} team handles the cases of group {a}.",
              "Cases in group {a} are handled by the {t} team.",
              "Responsibility for the cases of group {a} lies with the {t} team."]
TOP_NOTE = ["Group {a} is the top-level group.",
            "No group contains group {a}.",
            "Group {a} sits at the top of the register."]
UP_TEXT = ["Who is responsible for case {x}?",
           "Which team is case {x} assigned to?",
           "Case {x} is handled by which team?"]
DOWN_TEXT = ["Which of these cases is the {t} team responsible for?",
             "Which case below is handled by the {t} team?"]
CONFIRM_TEXT = {0: ["Does the {t} team handle case {x}?"],
                1: ["Is case {x} handled by the {t} team?",
                    "Is the {t} team responsible for case {x}?",
                    "Does case {x} go to the {t} team?"]}
HEADER_1 = [("Reference notes from the group register",
             "Notes taken from the group register"),
            ("Rule: a case goes to the team named by its nearest enclosing group.",
             "How cases are assigned: the closest group that contains a case and names a team decides "
             "which team handles it."),
            ("To find it, go up from the case one group at a time until a group names a team.",
             "Starting at the case, move to the containing group, then to its container, and stop at the "
             "first group that names a team."),
            ("A chain is written like this:", "Chains are written as follows:")]


def pick(options, *key):
    """A stable choice per item (the same in every run and on every machine)."""
    return options[zlib.crc32("|".join(map(str, key)).encode()) % len(options)]


def normalize(data):
    """The data with the facts made explicit: each item's team (if it names one) and each down
    question's team, read from the data's own wording."""
    data = copy.deepcopy(data)
    for it in data["items"]:
        m = NOTE.match(it["text"]) or TOP.match(it["text"])
        if not m:
            raise SystemExit(f"unknown note: {it['text']!r}")
        it["team"] = m.groups()[-1]
    for q in data["questions"]:
        if q.get("type", "up") == "down":
            q["team"] = DOWN_Q.match(q["q"]).group(1)
        else:
            q["case"] = UP_Q.match(q["q"]).group(1)
    return data


def rephrase(data, level):
    """The same data in the wording of ``level`` (0: unchanged). Facts come from normalize()."""
    if level == 0:
        return data
    data = copy.deepcopy(data)
    for old, new in HEADER_1:
        data["header"] = data["header"].replace(old, new)
    for it in data["items"]:
        m, top = NOTE.match(it["text"]), TOP.match(it["text"])
        t = it["team"]
        if top:
            text = pick(TOP_NOTE, level, it["id"]).format(a=it["id"])
            if t:
                text += " " + pick(TEAM_NAMED, level, it["id"], "t").format(t=t, a=it["id"])
        else:
            kind, a, b = m.group(1), m.group(2), m.group(3)
            member = pick(MEMBER, level, a)
            text = member.format(K=kind, k=kind.lower(), a=a, b=b)
            if t:
                # a pronoun only where "it" can only mean the item itself
                pool = TEAM_PRONOUN if member.startswith("{K}") else TEAM_NAMED
                team = pick(pool, level, a, "t").format(t=t, a=a)
                text = team + " " + text if pick([0, 1], level, a, "order") and pool is TEAM_NAMED \
                    else text + " " + team
        it["text"] = text
    for q in data["questions"]:
        if q.get("type", "up") == "down":
            q["q"] = pick(DOWN_TEXT, level, q["q"], tuple(q["options"])).format(t=q["team"])
        else:
            q["q"] = up_text(q["case"], level)
    return data


def up_text(case, level):
    return "Which team handles case {x}?".format(x=case) if level == 0 else \
        pick(UP_TEXT, level, case).format(x=case)


def confirm_text(team, case, level):
    return pick(CONFIRM_TEXT[min(level, 1)], level, case, team).format(t=team, x=case)


# ---------------------------------------------------------------- dictionaries and views

def add_document(sd, data, number):
    """The data set's items as context ``number`` of sd; the data set's header opens the root's
    text. Returns {item id: token id}."""
    ids = {}
    for it in data["items"]:                       # parents come before children
        if it["parent"] is None:
            t = sd.open_context(number)
            text = data["header"] + it["text"]
        else:
            t = sd.add(ids[it["parent"]])
            text = it["text"]
        sd.set_cell(t, 1, text)
        if it["team"]:
            sd.define(t, "team", it["team"])        # the data's rule, as a definition
        ids[it["id"]] = t
    return ids


def view_mask(view, HEADER, TAIL=-2):
    """The model interface's attention rule as a boolean matrix (numpy, fast)."""
    seg = np.array(view.segment_of)
    L, S = len(seg), len(view.segments)
    vis = np.zeros((max(S, 1), max(S, 1)), dtype=bool)
    for i in range(S):
        vis[i, view.visible(i)] = True
    allowed = np.tril(np.ones((L, L), dtype=bool))
    rows = np.where(seg >= 0)[0]
    if len(rows):
        sub = np.zeros((len(rows), L), dtype=bool)
        sub[:, seg == HEADER] = True
        cols = np.where(seg >= 0)[0]
        sub[:, cols] = vis[seg[rows][:, None], seg[cols][None, :]]
        allowed[rows] &= sub
    if view.tail_sees is not None:                     # a scoped tail
        tail = np.where(seg == TAIL)[0]
        ok = (seg == HEADER) | (seg == TAIL) | np.isin(seg, sorted(view.tail_sees))
        allowed[tail] &= ok[None, :]
    return allowed


# ---------------------------------------------------------------- model parts (lm.py)

def build_caches(model, view, header_layers):
    """Every segment once: past = the header and its ancestors' caches; its own positions."""
    from lm import _concat, run_segment
    caches = {}
    for i, s in enumerate(view.segments):
        past = [header_layers] + [caches[view.segments[k].token] for k in view.visible(i)[:-1]]
        layers = _concat(past)
        allowed = np.ones(layers[0][0].shape[2], dtype=bool)
        ids = view.input_ids[s.start:s.start + s.length]
        pos = view.positions[s.start:s.start + s.length]
        _, own = run_segment(model, ids, pos, layers, allowed)
        caches[s.token] = own
    return caches


def score_cached(model, header_layers, caches, view, q_ids, options):
    """Assemble header + every segment's cache (by id), then process question and option."""
    import torch
    from lm import _concat, run_segment
    layers = _concat([header_layers] + [caches[s.token] for s in view.segments])
    allowed = np.ones(layers[0][0].shape[2], dtype=bool)
    out = []
    for o in options:
        tv = view.with_tail(q_ids + o)
        ids, pos = tv.input_ids[tv.tail_start:], tv.positions[tv.tail_start:]
        logits, _ = run_segment(model, ids, pos, layers, allowed)
        logp = torch.log_softmax(logits, dim=-1)
        rows = list(range(len(q_ids) - 1, len(q_ids) - 1 + len(o)))
        out.append(float(logp[rows].gather(1, torch.tensor(o)[:, None]).mean()))
    return out


def score_scoped(model, header_layers, caches, view, scope, q_ids, options):
    """Assemble the header and the caches of the scope only, then question and option; the
    positions are those of the view's scoped tail."""
    import torch
    from lm import _concat, run_segment
    order = [s.token for s in view.segments if s.token in scope]
    layers = _concat([header_layers] + [caches[t] for t in order])
    allowed = np.ones(layers[0][0].shape[2], dtype=bool)
    out = []
    for o in options:
        tv = view.with_tail(q_ids + o, sees=scope)
        ids, pos = tv.input_ids[tv.tail_start:], tv.positions[tv.tail_start:]
        logits, _ = run_segment(model, ids, pos, layers, allowed)
        logp = torch.log_softmax(logits, dim=-1)
        rows = list(range(len(q_ids) - 1, len(q_ids) - 1 + len(o)))
        out.append(float(logp[rows].gather(1, torch.tensor(o)[:, None]).mean()))
    return out


def score_flat_text(model, header, text_ids, q_ids, options):
    """A full pass per option over header + text + question + option, plain causal."""
    import torch
    from lm import forward
    out = []
    for o in options:
        ids = header + text_ids + q_ids + o
        logits = forward(model, ids)
        logp = torch.log_softmax(logits, dim=-1)
        a = len(header) + len(text_ids) + len(q_ids)
        rows = list(range(a - 1, a - 1 + len(o)))
        out.append(float(logp[rows].gather(1, torch.tensor(o)[:, None]).mean()))
    return out


def flat_prefix(model, view):
    """The whole prompt once, plain causal attention, consecutive positions: its layers."""
    from lm import run_segment
    _, layers = run_segment(model, view.input_ids, range(len(view.input_ids)), [], np.zeros(0, dtype=bool))
    return layers


def score_flat_cached(model, layers, view, q_ids, options):
    """Question and option after the flat prefix (positions continue consecutively)."""
    import torch
    from lm import run_segment
    L = len(view.input_ids)
    allowed = np.ones(L, dtype=bool)
    out = []
    for o in options:
        ids = q_ids + o
        logits, _ = run_segment(model, ids, range(L, L + len(ids)), layers, allowed)
        logp = torch.log_softmax(logits, dim=-1)
        rows = list(range(len(q_ids) - 1, len(q_ids) - 1 + len(o)))
        out.append(float(logp[rows].gather(1, torch.tensor(o)[:, None]).mean()))
    return out


def score_full(model, view, q_ids, options, HEADER, structured=True, sees=None):
    """A full pass per option: structured (the interface's mask and positions) or flat."""
    import torch
    from lm import forward
    out = []
    for o in options:
        tv = view.with_tail(q_ids + o, sees=sees)
        if structured:
            logits = forward(model, tv.input_ids, view_mask(tv, HEADER), np.array(tv.positions))
        else:
            logits = forward(model, tv.input_ids)
        logp = torch.log_softmax(logits, dim=-1)
        a = tv.tail_start + len(q_ids)
        rows = list(range(a - 1, a - 1 + len(o)))
        out.append(float(logp[rows].gather(1, torch.tensor(o)[:, None]).mean()))
    return out


# ---------------------------------------------------------------- one prose level

def run_level(level, base_sets, names, args, model, tokenize, bos, TOL, lib):
    ScopedDictionary, HEADER, build_view, path = lib
    sets = [rephrase(d, level) for d in base_sets]
    header = list(bos) + tokenize(PROMPT_HEADER)
    tasks = set(args.tasks.split(","))
    check = args.check if level == args.levels[0] else 0
    schemes = args.scheme_list

    alone, merged, item_ids = [], ScopedDictionary(), []
    for k, data in enumerate(sets):
        sd = ScopedDictionary()
        ids = add_document(sd, data, k)
        if ids != add_document(merged, data, k):
            raise SystemExit(f"{names[k]}: ids differ between the dictionaries")
        alone.append(sd)
        item_ids.append(ids)
    teams_of = [sorted({it["team"] for it in d_["items"] if it["team"]}) for d_ in sets]

    def scope_of(k, items, cut=False):
        """The paths of the items up to the top; with ``cut`` each only up to the defining group."""
        items = items if isinstance(items, list) else [items]
        out = set()
        for it in items:
            t = item_ids[k][it]
            p = path(merged, t)
            if cut:
                d = merged.defined_at(t, "team")
                if d is not None:
                    p = p[p.index(d):]
            out.update(p)
        return out

    def view_of(sd, contexts, scheme):
        tokens = [t for c in contexts for t in sd.subtree(c)]
        return build_view(sd, tokens, tokenize, header=header, separator="\n", positions=scheme, gap=args.gap)

    contexts = merged.contexts
    views = {s: {"all": view_of(merged, contexts, s),
                 "one": [view_of(merged, [c], s) for c in contexts]} for s in schemes}
    first = views[schemes[0]]
    print(f"\nprose level {level}: {len(sets)} data sets, {len(merged)} tokens; merged prompt "
          f"{len(first['all'].input_ids)} model tokens", flush=True)
    print("  e.g. " + " | ".join(it["text"] for it in sets[0]["items"][1:4]))

    # the confirmation claims of every up question (the same at every level)
    claims = []
    for k, data in enumerate(sets):
        for qi, q in enumerate(data["questions"]):
            if q.get("type", "up") != "up":
                continue
            x = q["case"]
            t = item_ids[k][x]
            exact = merged.lookup(t, "team", None)
            d = merged.defined_at(t, "team")
            p = path(merged, t)
            above = [merged.lookup(g, "team", None) for g in reversed(p[:p.index(d)])
                     if merged.defined_at(g, "team") == g]
            above = [a for a in above if a != exact]
            wrong = [o for o in q["options"] if o != exact]
            near, kind = (above[0], "overridden") if above else (wrong[0], "option")
            other = next(o for o in wrong if o != near)
            for claim, team in (("pos", exact), ("near", near), ("other", other)):
                claims.append({"k": k, "set": names[k], "q": qi, "hops": q.get("hops"), "case": x,
                               "claim": claim, "team": team, "exact": exact,
                               "near_kind": kind if claim == "near" else None,
                               "expect": 0 if claim == "pos" else 1})

    if args.dry:
        for k, d_ in enumerate(sets):
            for q in d_["questions"]:
                if q.get("type", "up") == "down":
                    hits = [i for i, X in enumerate(q["options"])
                            if merged.lookup(item_ids[k][X], "team", None) == q["team"]]
                    if hits != [q["answer"]]:
                        raise SystemExit("a down question has no single right case")
                else:
                    if merged.lookup(item_ids[k][q["case"]], "team", None) != q["options"][q["answer"]]:
                        raise SystemExit("an up question's answer is not the dictionary's")
        kinds = [c["near_kind"] for c in claims if c["claim"] == "near"]
        print(f"  dry run: answers agree with the dictionary; {len(claims)} confirmation claims, "
              f"near claims overridden {kinds.count('overridden')}, option {kinds.count('option')}")
        print("  questions: " + " | ".join([sets[0]["questions"][0]["q"], sets[0]["questions"][-1]["q"],
                                           confirm_text(claims[0]["team"], claims[0]["case"], level)]))
        return {"level": level, "rows": [], "confirm": [], "checks": [], "claims": len(claims)}

    from lm import run_segment
    _, header_layers = run_segment(model, header, range(len(header)), [], np.zeros(0, dtype=bool))
    caches, t_build = {s: {} for s in schemes}, {s: 0.0 for s in schemes}
    for s in schemes:
        for sd in alone:
            v = view_of(sd, [sd.contexts[0]], s)
            t0 = time.perf_counter()
            caches[s].update(build_caches(model, v, header_layers))
            t_build[s] += time.perf_counter() - t0
        print(f"  {s}: caches for {len(caches[s])} segments, built apart in {t_build[s]:.1f}s", flush=True)
    t0 = time.perf_counter()
    flat = {"all": flat_prefix(model, first["all"]), "one": [flat_prefix(model, v) for v in first["one"]]}
    t_flat = time.perf_counter() - t0

    def scope_text(sc):
        return [i for seg in first["all"].segments if seg.token in sc
                for i in first["all"].input_ids[seg.start:seg.start + seg.length]]

    def add_check(out, s, prompt, k, qi, full, cached, t_full, t_cached, tokens):
        out.append({"scheme": s, "prompt": prompt, "set": names[k], "q": qi,
                    "diff": max(abs(a - b) for a, b in zip(full, cached)),
                    "same_pick": int(np.argmax(full)) == int(np.argmax(cached)),
                    "t_full": t_full, "t_cached": t_cached, "tokens": tokens})

    rows, checks, struct_checked = [], [], set()
    if "select" in tasks:
        for k, data in enumerate(sets):
            for qi, q in enumerate(data["questions"]):
                q_ids = tokenize(QUESTION.format(q=q["q"]))
                opts = [tokenize(" " + o) for o in q["options"]]
                row = {"set": names[k], "q": qi, "answer": q["answer"], "type": q.get("type", "up"),
                       "hops": q.get("hops"), "text": q["q"], "scores": {}, "t_cached": {}}
                sc, cut = scope_of(k, q["scope"]), scope_of(k, q["scope"], cut=True)
                row["scope_size"], row["cut_size"] = len(sc), len(cut)
                for s in schemes:
                    for label, sel in (("scope", sc), ("cut", cut)):
                        t0 = time.perf_counter()
                        row["scores"][f"{s}/{label}"] = score_scoped(model, header_layers, caches[s],
                                                                     views[s]["all"], sel, q_ids, opts)
                        row["t_cached"][f"{s}/{label}"] = time.perf_counter() - t0
                    if qi < check:
                        t0 = time.perf_counter()
                        full = score_full(model, views[s]["all"], q_ids, opts, HEADER, structured=True, sees=sc)
                        add_check(checks, s, "scope", k, qi, full, row["scores"][f"{s}/scope"],
                                  time.perf_counter() - t0, row["t_cached"][f"{s}/scope"],
                                  len(views[s]["all"].input_ids))
                    t0 = time.perf_counter()
                    if row["type"] == "down":
                        T, teams = q["team"], teams_of[k]
                        t_ids = [tokenize(" " + t) for t in teams]
                        vec, sub = [], []
                        for X in q["options"]:
                            xq = tokenize(QUESTION.format(q=up_text(X, level)))
                            xcut = scope_of(k, X, cut=True)
                            xs = score_scoped(model, header_layers, caches[s], views[s]["all"], xcut, xq, t_ids)
                            i = teams.index(T)
                            vec.append(xs[i] - max(v for j, v in enumerate(xs) if j != i))
                            sub.append({"case": X, "scores": xs, "pick": teams[int(np.argmax(xs))],
                                        "exact": merged.lookup(item_ids[k][X], "team", None)})
                            if check and (k, s) not in struct_checked:
                                struct_checked.add((k, s))
                                t1 = time.perf_counter()
                                full = score_full(model, views[s]["one"][k], xq, t_ids, HEADER, structured=True,
                                                  sees=xcut)
                                add_check(checks, s, "struct", k, qi, full, xs, time.perf_counter() - t1, None,
                                          len(views[s]["one"][k].input_ids))
                        row["scores"][f"{s}/struct"] = vec
                        row.setdefault("sub", {})[f"{s}/struct"] = sub
                        row["teams"] = teams
                        row["t_cached"][f"{s}/struct"] = time.perf_counter() - t0
                    else:
                        row["scores"][f"{s}/struct"] = row["scores"][f"{s}/cut"]
                        row["t_cached"][f"{s}/struct"] = row["t_cached"][f"{s}/cut"]
                t0 = time.perf_counter()
                row["scores"]["flat/scope"] = score_flat_text(model, header, scope_text(sc), q_ids, opts)
                row["t_cached"]["flat/scope"] = time.perf_counter() - t0
                for label, v, layers, n in (("one", first["one"][k], flat["one"][k], check),
                                            ("all", first["all"], flat["all"], 0)):
                    t0 = time.perf_counter()
                    row["scores"][f"flat/{label}"] = score_flat_cached(model, layers, v, q_ids, opts)
                    row["t_cached"][f"flat/{label}"] = time.perf_counter() - t0
                    if qi < n:
                        t0 = time.perf_counter()
                        full = score_full(model, v, q_ids, opts, HEADER, structured=False)
                        add_check(checks, "flat", label, k, qi, full, row["scores"][f"flat/{label}"],
                                  time.perf_counter() - t0, row["t_cached"][f"flat/{label}"], len(v.input_ids))
                rows.append(row)
                picks = " ".join(f"{key}:{int(np.argmax(v))}" for key, v in row["scores"].items())
                print(f"  p{level} {names[k]} q{qi} ({row['type']}, {row['hops']} hops, answer {q['answer']}): {picks}",
                      flush=True)

    confirm = []
    if "confirm" in tasks:
        yn = [tokenize(o) for o in YES_NO]
        for c in claims:
            k = c["k"]
            q_ids = tokenize(QUESTION.format(q=confirm_text(c["team"], c["case"], level)))
            sc, cut = scope_of(k, c["case"]), scope_of(k, c["case"], cut=True)
            row = {key: c[key] for key in ("set", "q", "hops", "case", "claim", "team", "exact",
                                           "near_kind", "expect")}
            row["text"] = confirm_text(c["team"], c["case"], level)
            row["scores"] = {}
            for s in schemes:
                for label, sel in (("cut", cut), ("scope", sc)):
                    row["scores"][f"{s}/{label}"] = score_scoped(model, header_layers, caches[s], views[s]["all"],
                                                                 sel, q_ids, yn)
            row["scores"]["flat/scope"] = score_flat_text(model, header, scope_text(sc), q_ids, yn)
            row["scores"]["flat/one"] = score_flat_cached(model, flat["one"][k], first["one"][k], q_ids, yn)
            row["scores"]["flat/all"] = score_flat_cached(model, flat["all"], first["all"], q_ids, yn)
            confirm.append(row)
            said = " ".join(f"{key}:{'yn'[int(np.argmax(v))]}" for key, v in row["scores"].items())
            print(f"  p{level} confirm {c['set']} q{c['q']} {c['claim']} {c['team']} "
                  f"(expect {'yn'[c['expect']]}): {said}", flush=True)

    return {"level": level, "rows": rows, "confirm": confirm, "checks": checks,
            "t_build": t_build, "t_flat_prefix": t_flat, "header": sets[0]["header"]}


# ---------------------------------------------------------------- report

def margin(v):
    v = sorted(v)
    return v[-1] - v[-2]


def report(results, args, names, sets_by_name, TOL):
    schemes = args.scheme_list
    sel_keys = ([f"{s}/struct" for s in schemes] + [f"{s}/cut" for s in schemes] +
                [f"{s}/scope" for s in schemes] + ["flat/scope", "flat/one", "flat/all"])
    con_keys = [f"{s}/cut" for s in schemes] + [f"{s}/scope" for s in schemes] + ["flat/scope", "flat/one", "flat/all"]
    C = args.confident

    def ok(r, k):
        return int(np.argmax(r["scores"][k])) == (r["answer"] if "answer" in r else r["expect"])

    lines = [f"STRUCTURED DICTIONARY CACHE 5, {args.model}, data {', '.join(names)}, schemes "
             f"{', '.join(schemes)} (gap {args.gap}), prose levels {args.prose}, tasks {args.tasks}; "
             f"questions numbered as in the JSON (from 0); confident = margin >= {C}"]
    for res in results:
        lv, rows, conf, checks = res["level"], res["rows"], res["confirm"], res["checks"]
        lines += ["", "=" * 100, f"PROSE LEVEL {lv}", "=" * 100]
        if checks:
            lines += ["", "Exactness (full pass against caches built apart, assembled by id)"]
            for s in schemes + ["flat"]:
                for p in ("scope", "struct", "one"):
                    cs = [c for c in checks if c["scheme"] == s and c["prompt"] == p]
                    if cs:
                        worst = max(c["diff"] for c in cs)
                        lines.append(f"  {s:5} {p:6}: {len(cs)} checks, max |difference| {worst:.2e} "
                                     f"({'PASS' if worst <= TOL else 'FAIL'}), same pick "
                                     f"{sum(c['same_pick'] for c in cs)}/{len(cs)}")
        if rows:
            lines += ["", f"Selection questions: accuracy (chance 0.25)",
                      "  " + " ".join(f"{k:>12}" for k in ["", *sel_keys])]
            groups = [("all questions", rows)]
            for t in sorted({r["type"] for r in rows}):
                groups.append((f"direction {t}", [r for r in rows if r["type"] == t]))
            for h in sorted({r["hops"] for r in rows if r["hops"] is not None}):
                groups.append((f"{h} hops", [r for r in rows if r["hops"] == h]))
            for n in names:
                groups.append((n, [r for r in rows if r["set"] == n]))
            for label, rs in groups:
                lines.append(f"  {label + f' ({len(rs)})':>22} " +
                             " ".join(f"{sum(ok(r, k) for r in rs) / max(len(rs), 1):12.2f}" for k in sel_keys))
            lines += ["", "Selection questions: reliability",
                      f"  {'':>12} {'right':>6} {'wrong':>6} {'median margin right':>20} {'wrong':>7} "
                      f"{'confident wrong':>16} {'wrong max margin':>17}"]
            for k in sel_keys:
                right = [margin(r["scores"][k]) for r in rows if ok(r, k)]
                wrong = [margin(r["scores"][k]) for r in rows if not ok(r, k)]
                lines.append(f"  {k:>12} {len(right):6d} {len(wrong):6d} "
                             f"{(np.median(right) if right else float('nan')):20.2f} "
                             f"{(np.median(wrong) if wrong else float('nan')):7.2f} "
                             f"{sum(m >= C for m in wrong):16d} {(max(wrong) if wrong else float('nan')):17.2f}")
            for s in schemes:
                subs = [x for r in rows if r["type"] == "down" for x in r["sub"][f"{s}/struct"]]
                if subs:
                    one = sum(1 for r in rows if r["type"] == "down"
                              and sum(v > 0 for v in r["scores"][f"{s}/struct"]) == 1)
                    lines.append(f"  {s}/struct down questions: up answers per option right "
                                 f"{sum(x['pick'] == x['exact'] for x in subs)}/{len(subs)}, exactly one case "
                                 f"answered T in {one}/{sum(r['type'] == 'down' for r in rows)}")
            lines += ["", "Selection questions: structured wrong answers, with the dictionary's exact answer"]
            for key in [f"{x}/{c}" for c in ("struct", "cut") for x in schemes]:
                wrong = [r for r in rows if not ok(r, key)]
                lines.append(f"  {key}: {len(wrong)} wrong of {len(rows)}")
                size = "cut_size"
                for r in wrong[:40]:
                    q = sets_by_name[r["set"]]["questions"][r["q"]]
                    got = q["options"][int(np.argmax(r["scores"][key]))]
                    lines.append(f"    {r['set']} q{r['q']} ({r['type']}, {r['hops']} hops, {r[size]} segments, "
                                 f"margin {margin(r['scores'][key]):.2f}): {r['text']} -> {got}; "
                                 f"exact: {q['options'][r['answer']]}")
                    for x in r.get("sub", {}).get(key, []):
                        if x["pick"] != x["exact"]:
                            lines.append(f"      case {x['case']}: answered {x['pick']}, exact {x['exact']}")
        if conf:
            lines += ["", "Confirmation questions (yes/no): right answers per claim; false yes = a wrong claim accepted",
                      f"  {'':>12} {'pos (yes)':>10} {'near (no)':>10} {'other (no)':>11} {'all':>6} "
                      f"{'false yes':>10} {'confident false yes':>20} {'max margin false yes':>21} "
                      f"{'confident wrong':>16} {'answers yes':>12}"]
            for k in con_keys:
                by = {c: [r for r in conf if r["claim"] == c] for c in ("pos", "near", "other")}
                acc = {c: sum(ok(r, k) for r in rs) for c, rs in by.items()}
                neg = by["near"] + by["other"]
                fy = [r for r in neg if not ok(r, k)]
                wrong = [r for r in conf if not ok(r, k)]
                yes = sum(int(np.argmax(r["scores"][k])) == 0 for r in conf)
                lines.append(f"  {k:>12} {acc['pos']:4d}/{len(by['pos']):<5d} {acc['near']:4d}/{len(by['near']):<5d} "
                             f"{acc['other']:4d}/{len(by['other']):<6d} {sum(acc.values()) / max(len(conf), 1):6.2f} "
                             f"{len(fy):10d} {sum(margin(r['scores'][k]) >= C for r in fy):20d} "
                             f"{(max(margin(r['scores'][k]) for r in fy) if fy else float('nan')):21.2f} "
                             f"{sum(margin(r['scores'][k]) >= C for r in wrong):16d} {yes:7d}/{len(conf)}")
            kinds = [r["near_kind"] for r in conf if r["claim"] == "near"]
            lines.append(f"  near claims: {kinds.count('overridden')} name a team overridden on the case's path, "
                         f"{kinds.count('option')} a wrong option")
            for k in con_keys[:len(schemes)]:
                wrong = [r for r in conf if not ok(r, k)]
                lines.append(f"  {k}: {len(wrong)} wrong of {len(conf)}")
                for r in wrong[:40]:
                    lines.append(f"    {r['set']} q{r['q']} {r['claim']} ({r['hops']} hops, margin "
                                 f"{margin(r['scores'][k]):.2f}): {r['text']} -> "
                                 f"{'Yes' if int(np.argmax(r['scores'][k])) == 0 else 'No'}; exact team {r['exact']}")
    if len(results) > 1:
        lines += ["", "=" * 100, "PROSE LEVELS COMPARED (accuracy; same structure, other words)", "=" * 100]
        hdr = "  " + f"{'':>26}" + " ".join(f"{'p' + str(r['level']):>12}" for r in results)
        if results[0]["rows"]:
            lines += ["", "Selection questions", hdr]
            for k in sel_keys:
                lines.append(f"  {k:>26}" + " ".join(
                    f"{sum(ok(r, k) for r in res['rows']) / len(res['rows']):12.2f}" for res in results))
        if results[0]["confirm"]:
            lines += ["", "Confirmation questions (all claims; false yes in brackets)", hdr]
            for k in con_keys:
                cells = []
                for res in results:
                    conf = res["confirm"]
                    fy = sum(not ok(r, k) for r in conf if r["claim"] != "pos")
                    cells.append(f"{sum(ok(r, k) for r in conf) / len(conf):.2f} ({fy})")
                lines.append(f"  {k:>26}" + " ".join(f"{c:>12}" for c in cells))
    return "\n".join(lines)


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--attn", default="eager")
    ap.add_argument("--sd", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python", "scoped_dictionary"),
                    help="folder of the ScopedDictionary Python package (default: this repository's)")
    ap.add_argument("--data", default=DEFAULT_DATA, help="comma-separated names in data/")
    ap.add_argument("--schemes", default="tree,block", help="position schemes: tree, block")
    ap.add_argument("--gap", type=int, default=64, help="block scheme: positions per block index")
    ap.add_argument("--prose", default="0,1", help="prose levels: 0 the data's wording, 1 paraphrased")
    ap.add_argument("--tasks", default="select,confirm", help="select (choose an option), confirm (yes/no)")
    ap.add_argument("--check", type=int, default=1, help="exactness checks per data set (first prose level)")
    ap.add_argument("--confident", type=float, default=1.0, help="margin from which an answer counts as confident")
    ap.add_argument("--dry", action="store_true", help="no model: build and check everything else")
    ap.add_argument("--out", default="results/sdcache5.json")
    args = ap.parse_args()
    args.levels = [int(x) for x in args.prose.split(",")]
    args.scheme_list = [s.strip() for s in args.schemes.split(",") if s.strip()]
    sys.path.insert(0, args.sd)
    from triordinal.scoped_dictionary import ScopedDictionary
    from triordinal.scoped_dictionary.model import HEADER, build_view, path
    lib = (ScopedDictionary, HEADER, build_view, path)

    here = os.path.dirname(os.path.abspath(__file__))
    names = [n.strip() for n in args.data.split(",") if n.strip()]
    base = []
    for n in names:
        with open(os.path.join(here, "data", n + ".json"), encoding="utf-8") as fh:
            base.append(normalize(json.load(fh)))

    if args.dry:
        model, bos, TOL = None, [], 1e-3

        def tokenize(text):                                   # a stand-in: one id per word
            return [sum(map(ord, w)) % 50000 for w in text.split()]
    else:
        from lm import TOL, check_custom_mask, load
        _, model, tokenize, bos = load(args.model, args.attn)
        print(f"custom-mask check: max |diff| = {check_custom_mask(model, tokenize, bos):.2e}")

    results = [run_level(lv, base, names, args, model, tokenize, bos, TOL, lib) for lv in args.levels]
    if args.dry:
        for lv in args.levels:
            r = [rephrase(d, lv) for d in base]
            print(f"prose level {lv}, header: {r[0]['header']}")
        print("No model was run.")
        return

    d = os.path.dirname(args.out)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"model": args.model, "data": names, "schemes": args.scheme_list, "gap": args.gap,
                   "prose": args.levels, "tasks": args.tasks, "levels": results}, fh, indent=1)
    text = report(results, args, names, dict(zip(names, base)), TOL)
    with open(args.out.replace(".json", "_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print("\n" + text)


if __name__ == "__main__":
    main()
