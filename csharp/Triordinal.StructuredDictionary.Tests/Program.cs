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

Console.WriteLine(failures == 0 ? "all tests passed" : $"{failures} failures");
return failures == 0 ? 0 : 1;
