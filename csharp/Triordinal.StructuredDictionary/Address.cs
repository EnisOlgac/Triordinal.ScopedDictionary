using System.Numerics;

namespace Triordinal.StructuredDictionary;

/// <summary>
/// The Canonical Triple-Graph on the odd integers (E. Olgac, preprint, Zenodo, 2026,
/// https://doi.org/10.5281/zenodo.17909390). For an active m (odd, not divisible by 3) and an
/// admissible exponent v, e(m, v) = (2^v m − 1) / 3 is a child of m; the parent of an odd n ≠ 1 is
/// (3n + 1) &gt;&gt; tzcnt(3n + 1). Mirrors triordinal.structured_dictionary.address (Python).
/// </summary>
public static class Ctg
{
    public static readonly BigInteger Root = BigInteger.One;

    static int Tz(BigInteger t) => (int)BigInteger.TrailingZeroCount(t);

    static void CheckHasParent(BigInteger n)
    {
        if (n <= 1 || n.IsEven)
            throw new ArgumentException($"{n} has no parent (it must be an odd integer > 1)");
    }

    /// <summary>An odd not divisible by 3: it has children in the CTG.</summary>
    public static bool IsActive(BigInteger n) => n.Sign > 0 && !n.IsEven && n % 3 != 0;

    /// <summary>(3n + 1) &gt;&gt; tzcnt(3n + 1).</summary>
    public static BigInteger ParentOf(BigInteger n)
    {
        CheckHasParent(n);
        var t = (n << 1) + n + 1;
        return t >> Tz(t);
    }

    /// <summary>The exponent of n in its parent's block: tzcnt(3n + 1).</summary>
    public static int ExponentOf(BigInteger n)
    {
        CheckHasParent(n);
        return Tz((n << 1) + n + 1);
    }

    /// <summary>e(m, v) = (2^v m − 1) / 3.</summary>
    public static BigInteger ChildOf(BigInteger m, int v)
    {
        if (m != Root && !IsActive(m))
            throw new ArgumentException($"{m} is not active and has no children");
        if (v < 1)
            throw new ArgumentException($"exponent {v} is not admissible for {m}");
        var num = (m << v) - 1;
        if (num % 3 != 0 || (m == Root && v == 2))
            throw new ArgumentException($"exponent {v} is not admissible for {m}");
        return num / 3;
    }

    /// <summary>The first admissible exponent of m (the root: 4).</summary>
    public static int FirstExponent(BigInteger m)
    {
        if (m == Root) return 4;
        if (!IsActive(m)) throw new ArgumentException($"{m} is not active and has no children");
        return m % 3 == 1 ? 2 : 1;
    }

    /// <summary>The exponent of the next active child of m after the one with exponent
    /// <paramref name="last"/> (0: the first).</summary>
    public static int NextExponent(BigInteger m, int last = 0)
    {
        int v = FirstExponent(m);
        while (v <= last) v += 2;
        while (ChildOf(m, v) % 3 == 0) v += 2;
        return v;
    }

    /// <summary>The index j of n in its parent's block, counted from the header (j = 0),
    /// inactive entries included: (v − first exponent) / 2; in base 4 the number of letters 1
    /// after the header word.</summary>
    public static int BlockIndex(BigInteger n) => (ExponentOf(n) - FirstExponent(ParentOf(n))) / 2;

    /// <summary>Roots of separate contexts: (1, 4), (1, 8), (1, 10), (1, 14), … with the values
    /// 5, 85, 341, 5461, …</summary>
    public static IEnumerable<Address> Roots()
    {
        int v = 0;
        while (true)
        {
            v = NextExponent(Root, v);
            yield return Address.RootAddress.Child(v);
        }
    }

    /// <summary>Pillar cell e ≥ 1 above the odd v: v &lt;&lt; e.</summary>
    public static BigInteger Cell(BigInteger v, int e)
    {
        if (v.IsEven || v.Sign <= 0 || e < 1)
            throw new ArgumentException("a pillar cell needs a positive odd v and e >= 1");
        return v << e;
    }

    /// <summary>The odd v and pillar index e of t (e = 0: t is the odd v itself).</summary>
    public static (BigInteger V, int E) Decode(BigInteger t)
    {
        if (t.Sign <= 0) throw new ArgumentException("a positive integer is required");
        int e = Tz(t);
        return (t >> e, e);
    }
}

/// <summary>An address: the root, or (parent address, exponent). Its integer is computed on
/// demand.</summary>
public sealed record Address(Address? Parent, int Exponent)
{
    public static readonly Address RootAddress = new(null, 0);

    public bool IsRoot => Parent is null;

    public Address Child(int v) => new(this, v);

    public int Depth
    {
        get
        {
            int d = 0;
            for (var a = this; a.Parent is not null; a = a.Parent) d++;
            return d;
        }
    }

    public BigInteger Value
    {
        get
        {
            var path = new List<int>();
            var a = this;
            while (a.Parent is not null) { path.Add(a.Exponent); a = a.Parent; }
            var n = Ctg.Root;
            for (int i = path.Count - 1; i >= 0; i--) n = Ctg.ChildOf(n, path[i]);
            return n;
        }
    }

    /// <summary>The address of the odd n, by walking inward to the root.</summary>
    public static Address Of(BigInteger n)
    {
        var path = new List<int>();
        while (n != Ctg.Root)
        {
            path.Add(Ctg.ExponentOf(n));
            n = Ctg.ParentOf(n);
        }
        var a = RootAddress;
        for (int i = path.Count - 1; i >= 0; i--) a = a.Child(path[i]);
        return a;
    }
}
