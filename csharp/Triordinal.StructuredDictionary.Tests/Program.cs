// Tests for the CTG address layer; the same cases as python/structured_dictionary/tests.
using System.Numerics;
using Triordinal.StructuredDictionary;

int failures = 0;
void Check(bool ok, string what)
{
    if (!ok) { failures++; Console.WriteLine($"FAIL {what}"); }
}

// the root's block: 5, 21, 85, 341; context roots skip the leaf 21
Check(Ctg.ChildOf(1, 4) == 5 && Ctg.ChildOf(1, 6) == 21 && Ctg.ChildOf(1, 8) == 85 && Ctg.ChildOf(1, 10) == 341, "root block");
Check(string.Join(",", Ctg.Roots().Take(4).Select(a => a.Value)) == "5,85,341,5461", "roots");

// first active children: of 5 -> 13, 53, 853; of 17 -> 11, 181, 725
foreach (var (m, expected) in new[] { (5, "13,53,853"), (17, "11,181,725") })
{
    var kids = new List<BigInteger>();
    int v = 0;
    for (int i = 0; i < 3; i++) { v = Ctg.NextExponent(m, v); kids.Add(Ctg.ChildOf(m, v)); }
    Check(string.Join(",", kids) == expected, $"children of {m}");
}

// parent and exponent invert child
for (int m = 1; m < 2000; m += 2)
{
    if (m != 1 && !Ctg.IsActive(m)) continue;
    int v = 0;
    for (int i = 0; i < 6; i++)
    {
        v = Ctg.NextExponent(m, v);
        var n = Ctg.ChildOf(m, v);
        Check(Ctg.ParentOf(n) == m && Ctg.ExponentOf(n) == v && Ctg.IsActive(n), $"parent of e({m},{v})");
    }
}

// addresses round trip
var a = Address.RootAddress;
for (int i = 0; i < 40; i++) a = a.Child(Ctg.NextExponent(a.Value));
Check(a.Depth == 40 && Address.Of(a.Value) == a, "address of a 40-step path");
for (int n = 3; n < 3000; n += 2) Check(Address.Of(n).Value == n, $"address of {n}");

// sibling step
foreach (int m in new[] { 1, 5, 7, 13, 17 })
{
    int v = Ctg.NextExponent(m);
    Check(Ctg.ChildOf(m, v + 2) == 4 * Ctg.ChildOf(m, v) + 1, $"sibling step at {m}");
}

// pillars
var seen = new HashSet<(BigInteger, int)>();
for (int t = 1; t < (1 << 14); t++)
{
    var (v, e) = Ctg.Decode(t);
    Check(!v.IsEven && (e == 0 ? v == t : Ctg.Cell(v, e) == t), $"decode {t}");
    seen.Add((v, e));
}
Check(seen.Count == (1 << 14) - 1, "pillar cells are distinct");

// errors
void Throws(Action f, string what)
{
    try { f(); Check(false, what); } catch (ArgumentException) { }
}
Throws(() => Ctg.ChildOf(3, 1), "3 is a leaf");
Throws(() => Ctg.ChildOf(5, 2), "odd exponents only for 5");
Throws(() => Ctg.ChildOf(1, 2), "the excluded self-loop");
Throws(() => Ctg.ParentOf(1), "the root has no parent");

// ---- StructuredDictionary ----------------------------------------------------------------

// contexts
{
    var sd = new StructuredDictionary();
    Check(sd.OpenContext() == 5 && sd.OpenContext() == 85 && sd.OpenContext() == 341, "contexts 5, 85, 341");
    var sd2 = new StructuredDictionary();
    Check(sd2.OpenContext(2) == 341 && sd2.OpenContext() == 5461, "context numbers");
    try { sd2.OpenContext(2); Check(false, "context opened twice"); } catch (ArgumentException) { }
}

// Structured.Dictionary's example: html 13 under 5, body 17, h1 11, 181, 725
{
    var sd = new StructuredDictionary();
    var doc = sd.OpenContext();
    var html = sd.Add(doc, new Dictionary<int, object?> { [1] = "html" });
    var body = sd.Add(html, new Dictionary<int, object?> { [1] = "body" });
    var h1s = Enumerable.Range(0, 3).Select(_ => sd.Add(body, new Dictionary<int, object?> { [1] = "h1" })).ToList();
    Check(doc == 5 && html == 13 && body == 17 && string.Join(",", h1s) == "11,181,725", "Structured.Dictionary ids");
    Check(sd.Cells(body).Count == 1 && (string?)sd.Cells(body)[34] == "body", "cells of body");
    Check((string?)sd[22] == "h1", "cell 22");
    try { _ = sd[17]; Check(false, "odd integer is not a cell"); } catch (KeyNotFoundException) { }
}

// inherited lookup, moves keep ids
{
    var sd = new StructuredDictionary();
    var c = sd.OpenContext();
    var ta = sd.Add(c);
    var b = sd.Add(ta);
    var x = sd.Add(b);
    sd.Define(c, "owner", "Harbor");
    sd.Define(b, "owner", "Atlas");
    Check((string?)sd.Lookup(x, "owner") == "Atlas" && sd.DefinedAt(x, "owner") == b, "lookup at b");
    Check((string?)sd.Lookup(ta, "owner") == "Harbor", "lookup at c");
    Check(!sd.TryLookup(ta, "nothing", out _), "nothing defined");
    sd.Move(x, ta);
    Check((string?)sd.Lookup(x, "owner") == "Harbor" && sd.BirthParent(x) == b && sd.Parent(x) == ta, "lookup after move");
}

// a reopened context does not reuse ids
{
    var sd = new StructuredDictionary();
    var c = sd.OpenContext(0);
    var first = Enumerable.Range(0, 3).Select(_ => sd.Add(c)).ToList();
    sd.Delete(c);
    Check(sd.OpenContext(0) == c, "reopen context 0");
    var again = Enumerable.Range(0, 3).Select(_ => sd.Add(c)).ToList();
    Check(!first.Intersect(again).Any(), "no reuse after reopening");
}

// random operations against a model
for (int seed = 0; seed < 30; seed++)
{
    var rnd = new Random(seed);
    var sd = new StructuredDictionary();
    var contexts = new List<BigInteger>();
    var parent = new Dictionary<BigInteger, BigInteger?>();
    var kids = new Dictionary<BigInteger, List<BigInteger>>();
    var defs = new Dictionary<BigInteger, Dictionary<string, object?>>();
    var born = new Dictionary<BigInteger, BigInteger>();
    var ever = new HashSet<BigInteger>();

    List<BigInteger> Sub(BigInteger t)
    {
        var o = new List<BigInteger> { t };
        foreach (var k in kids[t]) o.AddRange(Sub(k));
        return o;
    }
    List<BigInteger> Anc(BigInteger t)
    {
        var o = new List<BigInteger>();
        for (BigInteger? y = t; y is not null; y = parent[y.Value]) o.Add(y.Value);
        return o;
    }
    void Make(BigInteger t, BigInteger? p, int at = -1)
    {
        parent[t] = p; kids[t] = new(); defs[t] = new();
        if (p is null) contexts.Add(t);
        else if (at < 0) kids[p.Value].Add(t);
        else kids[p.Value].Insert(at, t);
        Check(!ever.Contains(t) && Ctg.IsActive(t) && Ctg.ParentOf(t) == born[t] && Address.Of(t).Value == t, $"new id {t}");
        ever.Add(t);
    }

    for (int step = 0; step < 300; step++)
    {
        var tokens = parent.Keys.ToList();
        var nonctx = tokens.Where(t => parent[t] is not null).ToList();
        double r = rnd.NextDouble();
        if (tokens.Count == 0 || r < 0.04) { var t = sd.OpenContext(); born[t] = 1; Make(t, null); }
        else if (r < 0.45) { var p = tokens[rnd.Next(tokens.Count)]; var t = sd.Add(p); born[t] = p; Make(t, p); }
        else if (r < 0.55 && nonctx.Count > 0)
        {
            var s = nonctx[rnd.Next(nonctx.Count)]; var p = parent[s]!.Value;
            var t = sd.AddAfter(s); born[t] = p; Make(t, p, kids[p].IndexOf(s) + 1);
        }
        else if (r < 0.62 && nonctx.Count > 0)
        {
            var s = nonctx[rnd.Next(nonctx.Count)]; var p = parent[s]!.Value;
            var t = sd.AddBefore(s); born[t] = p; Make(t, p, kids[p].IndexOf(s));
        }
        else if (r < 0.72 && nonctx.Count > 0)
        {
            var t = nonctx[rnd.Next(nonctx.Count)]; var p = tokens[rnd.Next(tokens.Count)];
            if (Sub(t).Contains(p))
            {
                try { sd.Move(t, p); Check(false, "move into own subtree"); } catch (ArgumentException) { }
            }
            else { sd.Move(t, p); kids[parent[t]!.Value].Remove(t); kids[p].Add(t); parent[t] = p; }
        }
        else if (r < 0.78)
        {
            var pool = nonctx.Count > 0 && rnd.NextDouble() < 0.9 ? nonctx : tokens;
            var t = pool[rnd.Next(pool.Count)];
            var gone = Sub(t);
            Check(sd.Delete(t).SequenceEqual(gone), "delete returns the subtree");
            if (parent[t] is null) contexts.Remove(t); else kids[parent[t]!.Value].Remove(t);
            foreach (var g in gone) { parent.Remove(g); kids.Remove(g); defs.Remove(g); }
        }
        else
        {
            var t = tokens[rnd.Next(tokens.Count)]; var name = $"n{rnd.Next(5)}";
            sd.Define(t, name, step); defs[t][name] = step;
        }

        if (step % 10 != 0 && step != 299) continue;
        var order = contexts.SelectMany(Sub).ToList();
        Check(sd.ReadingOrder().SequenceEqual(order), $"reading order, seed {seed} step {step}");
        Check(sd.Contexts.SequenceEqual(contexts) && sd.Count == parent.Count, "contexts and count");
        foreach (var t in parent.Keys)
        {
            var anc = Anc(t);
            Check(sd.Parent(t) == parent[t] && sd.Children(t).SequenceEqual(kids[t]), "parent and children");
            Check(sd.ContextOf(t) == anc[^1] && sd.Depth(t) == anc.Count - 1, "context and depth");
            for (int i = 0; i < 5; i++)
            {
                var name = $"n{i}";
                var at = anc.FirstOrDefault(y => defs[y].ContainsKey(name), BigInteger.Zero);
                bool found = sd.TryLookup(t, name, out var got);
                Check(found == (at != 0) && (!found || Equals(got, defs[at][name])), "lookup");
            }
        }
        var all = parent.Keys.ToList();
        if (all.Count == 0) continue;
        for (int i = 0; i < 50; i++)
        {
            var u = all[rnd.Next(all.Count)]; var v = all[rnd.Next(all.Count)];
            Check(sd.IsAncestor(u, v) == (u != v && Anc(v).Contains(u)), "is ancestor");
        }
        foreach (int k in new[] { 1, 2, 5 })
            for (int i = 0; i < 20; i++)
            {
                var group = Enumerable.Range(0, k).Select(_ => all[rnd.Next(all.Count)]).ToList();
                var common = new HashSet<BigInteger>(Anc(group[0]));
                foreach (var g in group.Skip(1)) common.IntersectWith(Anc(g));
                BigInteger? want = Anc(group[0]).Where(common.Contains).Select(y => (BigInteger?)y).FirstOrDefault();
                Check(sd.CommonAncestor(group) == want, "common ancestor");
            }
    }
}

// ---- HTML front end: the same as the original parser (python/structured_dictionary/tests/data) --------

{
    var dir = new DirectoryInfo(AppContext.BaseDirectory);
    while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "python", "structured_dictionary", "tests", "data", "golden.json")))
        dir = dir.Parent;
    if (dir is null) Check(false, "golden.json not found above " + AppContext.BaseDirectory);
    else
    {
        var dataDir = Path.Combine(dir.FullName, "python", "structured_dictionary", "tests", "data");
        using var golden = System.Text.Json.JsonDocument.Parse(File.ReadAllText(Path.Combine(dataDir, "golden.json")));
        foreach (var entry in golden.RootElement.EnumerateObject())
        {
            var doc = HtmlFrontEnd.Parse(File.ReadAllText(Path.Combine(dataDir, entry.Name)));
            var want = entry.Value;
            var q1 = want.GetProperty("q1").EnumerateArray().Select(x => BigInteger.Parse(x.GetRawText())).ToList();
            Check(doc.Tokens().SequenceEqual(q1), $"{entry.Name}: tokens in reading order");
            foreach (var tok in want.GetProperty("tokens").EnumerateArray())
            {
                var id = BigInteger.Parse(tok.GetProperty("id").GetRawText());
                if (!doc.Sd.Contains(id)) { Check(false, $"{entry.Name}: token {id} missing"); continue; }
                var parentElement = tok.GetProperty("parent");
                BigInteger? wantParent = parentElement.ValueKind == System.Text.Json.JsonValueKind.Null
                    ? null : BigInteger.Parse(parentElement.GetRawText());
                Check(doc.Sd.Parent(id) == wantParent, $"{entry.Name}: parent of {id}");
                Check(doc.Tag(id) == tok.GetProperty("tag").GetString(), $"{entry.Name}: tag of {id}");
                var wantCells = tok.GetProperty("cells").EnumerateObject().ToDictionary(c => c.Name, c => c.Value.GetString());
                var gotCells = doc.Sd.Cells(id).ToDictionary(c => c.Key.ToString(), c => (string?)c.Value);
                Check(wantCells.Count == gotCells.Count
                      && wantCells.All(kv => gotCells.TryGetValue(kv.Key, out var got) && got == kv.Value),
                      $"{entry.Name}: cells of {id}");
            }
            var wantIndex = want.GetProperty("xref").EnumerateObject()
                .ToDictionary(e => e.Name, e => string.Join(",", e.Value.EnumerateArray().Select(x => x.GetRawText())));
            var gotIndex = doc.Xref.ToDictionary(kv => $"{kv.Key.Key}={kv.Key.Value}", kv => string.Join(",", kv.Value));
            Check(wantIndex.Count == gotIndex.Count
                  && wantIndex.All(kv => gotIndex.TryGetValue(kv.Key, out var got) && got == kv.Value),
                  $"{entry.Name}: attribute index");
        }

        // queries on the fourth sample
        var d4 = HtmlFrontEnd.Parse(File.ReadAllText(Path.Combine(dataDir, "Test.4.html")));
        var main = d4.FindById("main");
        Check(main is not null && d4.Tag(main.Value) == "div"
              && string.Join("|", d4.Attributes(main.Value)) == "id/main|class/content wide"
              && d4.Text(main.Value) is null, "find_by_id main");
        var items = d4.FindByClass("item");
        Check(string.Join("|", items.Select(t => d4.Text(t))) == "one|two <span>inline</span>|three", "items");
        Check(d4.Sd.CommonAncestor(items) == d4.Sd.Parent(items[0]), "common ancestor of the items");

        // two documents in one dictionary; context numbers give the same ids in a fresh one
        var shared = new StructuredDictionary();
        var t1 = File.ReadAllText(Path.Combine(dataDir, "Test.1.html"));
        var da = HtmlFrontEnd.Parse(t1, shared);
        var db = HtmlFrontEnd.Parse(t1, shared);
        var dc = HtmlFrontEnd.Parse(t1, context: 1);
        Check(da.Root == 5 && db.Root == 85 && !da.Tokens().Intersect(db.Tokens()).Any(), "two documents");
        Check(dc.Tokens().SequenceEqual(db.Tokens()), "context number 1 in a fresh dictionary");
    }
}

// ---- model interface ----------------------------------------------------------------------------

static List<int> ToyTokenize(string text) =>
    text.Split(new[] { ' ', '\t', '\n', '\r', '\f' }, StringSplitOptions.RemoveEmptyEntries)
        .Select(w => w.Sum(ch => (int)ch) % 50000).ToList();

// mask and positions against their definition
for (int seed = 0; seed < 25; seed++)
{
    var rnd = new Random(seed);
    var sd = new StructuredDictionary();
    var all = new List<BigInteger> { sd.OpenContext(), sd.OpenContext() };
    for (int i = 0; i < 60; i++)
    {
        var words = string.Join(" ", Enumerable.Range(0, rnd.Next(4)).Select(_ => $"w{rnd.Next(9)}"));
        all.Add(sd.Add(all[rnd.Next(all.Count)], new Dictionary<int, object?> { [1] = words }));
    }
    for (int i = 0; i < 10; i++)
    {
        var t = all[2 + rnd.Next(all.Count - 2)]; var p = all[rnd.Next(all.Count)];
        if (t != p && !sd.IsAncestor(t, p)) sd.Move(t, p);
    }
    var sel = all.OrderBy(_ => rnd.Next()).Take(1 + rnd.Next(all.Count - 1)).ToList();
    var header = new List<int> { 1, 2, 3 }.Take(rnd.Next(4)).ToList();
    var view = Model.BuildView(sd, sel, ToyTokenize, header).WithTail(new[] { 7, 8 });
    var selSet = new HashSet<BigInteger>(sel);
    Check(view.Segments.Select(x => x.Token).SequenceEqual(sd.ReadingOrder().Where(selSet.Contains)), "segments in reading order");
    int L = view.InputIds.Count;
    var mask = view.TokenMask();
    for (int i = 0; i < L; i++)
        for (int j = 0; j < L; j++)
        {
            int si = view.SegmentOf[i], sj = view.SegmentOf[j];
            bool want = j <= i && (si == ModelView.Header || si == ModelView.Tail || sj == ModelView.Header
                || (sj != ModelView.Tail && (sj == si || sd.IsAncestor(view.Segments[sj].Token, view.Segments[si].Token))));
            if (mask[i, j] != want) { Check(false, $"mask seed {seed} ({i},{j})"); goto nextSeed; }
        }
    for (int i = 0; i < view.Segments.Count; i++)
    {
        var s = view.Segments[i];
        var anc = Enumerable.Range(0, view.Segments.Count).Where(k => sd.IsAncestor(view.Segments[k].Token, s.Token)).ToList();
        Check(s.Position == header.Count + anc.Sum(k => view.Segments[k].Length) && s.Depth == anc.Count, "segment position");
        Check(view.Positions.Skip(s.Start).Take(s.Length).SequenceEqual(Enumerable.Range(s.Position, s.Length)), "token positions");
        Check(view.Visible(i).SequenceEqual(anc.Append(i).OrderBy(k => k)), "visible segments");
    }
    {
        int end = view.Segments.Select(x => x.Position + x.Length).Append(header.Count).Max();
        Check(view.Positions.Skip(view.TailStart).SequenceEqual(new[] { end, end + 1 }), "tail positions");
    }
    nextSeed:;
}

// block positions: header + ancestors' lengths + gap × (block indices of the ancestors and itself)
for (int seed = 0; seed < 15; seed++)
{
    var rnd = new Random(100 + seed);
    var sd = new StructuredDictionary();
    var all = new List<BigInteger> { sd.OpenContext(), sd.OpenContext() };
    for (int i = 0; i < 60; i++)
        all.Add(sd.Add(all[rnd.Next(all.Count)], new Dictionary<int, object?> { [1] = $"w{rnd.Next(9)} w{rnd.Next(9)}" }));
    var sel = all.OrderBy(_ => rnd.Next()).Take(1 + rnd.Next(all.Count - 1)).ToList();
    var header = new List<int> { 1, 2 }.Take(rnd.Next(3)).ToList();
    var tree = Model.BuildView(sd, sel, ToyTokenize, header);
    var block = Model.BuildView(sd, sel, ToyTokenize, header, positions: PositionScheme.Block, gap: 7);
    Check(block.InputIds.SequenceEqual(tree.InputIds), "block: same tokens");
    for (int i = 0; i < block.Segments.Count; i++)
    {
        var s = block.Segments[i];
        var anc = block.Visible(i).Take(block.Visible(i).Count - 1).ToList();
        int want = header.Count + anc.Sum(k => block.Segments[k].Length) + 7 * anc.Append(i).Sum(k => block.Segments[k].BlockIndex);
        Check(s.Position == want, $"block position, seed {seed}");
        foreach (var o in block.Segments)
            if (!ReferenceEquals(o, s) && o.Parent == s.Parent && o.BlockIndex != s.BlockIndex)
                Check(o.Position != s.Position, "siblings start apart");
    }
}

// a scoped tail: its mask, and the same visible keys and positions as a view of the scope alone
foreach (var scheme in new[] { PositionScheme.Tree, PositionScheme.Block })
    for (int seed = 0; seed < 15; seed++)
    {
        var rnd = new Random(200 + seed);
        var sd = new StructuredDictionary();
        var all = new List<BigInteger> { sd.OpenContext(), sd.OpenContext() };
        for (int i = 0; i < 60; i++)
            all.Add(sd.Add(all[rnd.Next(all.Count)], new Dictionary<int, object?> { [1] = $"w{rnd.Next(9)} w{rnd.Next(9)}" }));
        var pick = all[rnd.Next(all.Count)];
        var sc = rnd.NextDouble() < 0.5 ? Model.Scope(sd, pick) : Model.Path(sd, pick);
        var header = new List<int> { 1, 2 };
        var tv = Model.BuildView(sd, all, ToyTokenize, header, positions: scheme).WithTail(new[] { 7, 8, 9 }, sc);
        var scSet = new HashSet<BigInteger>(sc);
        for (int a2 = tv.TailStart; a2 < tv.InputIds.Count; a2++)
            for (int b2 = 0; b2 < tv.InputIds.Count; b2++)
            {
                int sb = tv.SegmentOf[b2];
                bool want = b2 <= a2 && (sb == ModelView.Header || sb == ModelView.Tail || (sb >= 0 && scSet.Contains(tv.Segments[sb].Token)));
                if (tv.Allowed(a2, b2) != want) { Check(false, $"scoped tail mask ({scheme}, seed {seed})"); break; }
            }
        var alone = Model.BuildView(sd, sc, ToyTokenize, header, positions: scheme).WithTail(new[] { 7, 8, 9 });

        static string Keys(ModelView v) => string.Join(" | ", Enumerable.Range(0, v.Segments.Count)
            .Where(k => v.TailSees is null || v.TailSees.Contains(k))
            .Select(k => v.Segments[k])
            .OrderBy(s => s.Token)
            .Select(s => $"{s.Token}: {string.Join(",", v.InputIds.Skip(s.Start).Take(s.Length))} @ {string.Join(",", v.Positions.Skip(s.Start).Take(s.Length))}"));

        Check(Keys(tv) == Keys(alone), $"scoped tail sees the scope's keys ({scheme}, seed {seed})");
        Check(tv.Positions.Skip(tv.TailStart).SequenceEqual(alone.Positions.Skip(alone.TailStart)), $"scoped tail positions ({scheme}, seed {seed})");
    }

// CTG coordinates come from the id
{
    var sd = new StructuredDictionary();
    var c = sd.OpenContext();
    var ta = sd.Add(c, new Dictionary<int, object?> { [1] = "a" });
    var tb = sd.Add(ta, new Dictionary<int, object?> { [1] = "b" });
    var x = sd.Add(tb, new Dictionary<int, object?> { [1] = "x" });
    var before = Model.BuildView(sd, new[] { c, ta, tb, x }, ToyTokenize).Segments[^1];
    sd.Move(x, c);
    var after = Model.BuildView(sd, new[] { c, ta, tb, x }, ToyTokenize).Segments[^1];
    Check(before.Depth == 3 && after.Depth == 1 && before.BirthDepth == 3 && after.BirthDepth == 3
          && before.BlockIndex == after.BlockIndex && after.BlockIndex == Ctg.BlockIndex(x), "birth coordinates");
}

// the cache signature of every token is the same in another dictionary and another selection
{
    var dir = new DirectoryInfo(AppContext.BaseDirectory);
    while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "python", "structured_dictionary", "tests", "data", "golden.json")))
        dir = dir.Parent;
    if (dir is not null)
    {
        var dataDir = Path.Combine(dir.FullName, "python", "structured_dictionary", "tests", "data");
        string Read(string f) => File.ReadAllText(Path.Combine(dataDir, f));
        var alone = HtmlFrontEnd.Parse(Read("Test.3.html"), context: 4);
        var other = new StructuredDictionary();
        HtmlFrontEnd.Parse(Read("Test.1.html"), other, 0);
        HtmlFrontEnd.Parse(Read("Test.4.html"), other, 2);
        var merged = HtmlFrontEnd.Parse(Read("Test.3.html"), other, 4);
        Check(alone.Tokens().SequenceEqual(merged.Tokens()), "equal ids in another dictionary");
        var header = ToyTokenize("you answer questions about the page");
        foreach (var scheme in new[] { PositionScheme.Tree, PositionScheme.Block })
        {
        var full = Model.BuildView(alone.Sd, alone.Tokens(), ToyTokenize, header, positions: scheme);

        static string Signature(ModelView v, BigInteger token)
        {
            int i = v.Segments.FindIndex(s => s.Token == token);
            return string.Join(" | ", v.Visible(i).Select(k =>
            {
                var s = v.Segments[k];
                return $"{s.Token}: {string.Join(",", v.InputIds.Skip(s.Start).Take(s.Length))} @ {string.Join(",", v.Positions.Skip(s.Start).Take(s.Length))}";
            }));
        }

        foreach (var t in alone.Tokens())
        {
            var part = Model.BuildView(merged.Sd, Model.Scope(merged.Sd, t), ToyTokenize, header, positions: scheme);
            Check(Signature(full, t) == Signature(part, t), $"cache signature of {t} ({scheme})");
        }
        }

        // selections
        var doc = HtmlFrontEnd.Parse(Read("Test.3.html"));
        var article = doc.Tokens().First(t => doc.Tag(t) == "article");
        var h1 = doc.Tokens().First(t => doc.Tag(t) == "h1");
        Check(string.Join(",", Model.Path(doc.Sd, h1).Select(doc.Tag)) == "root,html,body,main,article,h1", "path");
        Check(string.Join(",", Model.Scope(doc.Sd, article).Select(doc.Tag)) == "root,html,body,main,article,h1,p,p", "scope");
        var sv = Model.BuildView(doc.Sd, Model.Scope(doc.Sd, article), ToyTokenize);
        var p1 = sv.Segments[^2]; var p2 = sv.Segments[^1];
        Check(sv.Segments[p2.Parent!.Value].Token == article && p1.Position == p2.Position
              && !sv.Visible(sv.Segments.Count - 1).Contains(sv.Segments.Count - 2), "siblings share a start and do not see each other");
    }
}

Console.WriteLine(failures == 0 ? "all tests passed" : $"{failures} failures");
return failures == 0 ? 0 : 1;
