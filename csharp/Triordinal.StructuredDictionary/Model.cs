using System.Numerics;

namespace Triordinal.StructuredDictionary;

/// <summary>A dictionary token in a model view: its model tokens, positions and coordinates.</summary>
public sealed record Segment(
    BigInteger Token,      // the dictionary id (its cache key)
    int? Parent,           // index of the nearest selected ancestor segment, null at the top
    int Start,             // index of its first model token in InputIds
    int Length,            // number of model tokens
    int Position,          // tree position of its first model token
    int Depth,             // number of selected ancestors
    int BirthDepth,        // depth of its CTG address below its context (from the id)
    int BlockIndex)        // its index j in its birth parent's block (from the id)
{
    public BigInteger CacheKey => Token;
}

/// <summary>
/// Tokens of a StructuredDictionary as the input of a language model; mirrors
/// triordinal.structured_dictionary.model (Python), see its docstring. Causal attention in which a
/// segment's model tokens see the header and the model tokens of the segment's selected ancestors
/// and of itself (header and tail see everything before them); tree positions (a segment starts
/// right after its nearest selected ancestor's span), so a segment's keys, values and positions
/// depend on the header and its ancestry alone.
/// </summary>
public sealed class ModelView
{
    public const int Header = -1;
    public const int Tail = -2;

    internal ModelView(List<int> inputIds, List<int> positions, List<int> segmentOf, List<Segment> segments,
                       int headerLength, int tailStart, List<HashSet<int>> ancestors)
    {
        InputIds = inputIds;
        Positions = positions;
        SegmentOf = segmentOf;
        Segments = segments;
        HeaderLength = headerLength;
        TailStart = tailStart;
        _ancestors = ancestors;
    }

    readonly List<HashSet<int>> _ancestors;

    public List<int> InputIds { get; }
    public List<int> Positions { get; }
    /// <summary>Per model token: its segment index, Header or Tail.</summary>
    public List<int> SegmentOf { get; }
    public List<Segment> Segments { get; }
    public int HeaderLength { get; }
    /// <summary>Index of the first tail token; InputIds.Count when there is no tail.</summary>
    public int TailStart { get; }

    public List<BigInteger> CacheKeys => Segments.Select(s => s.Token).ToList();

    /// <summary>The segments that segment i sees: its selected ancestors and itself, top first.</summary>
    public List<int> Visible(int i)
    {
        var output = new List<int>();
        for (int? k = i; k is not null; k = Segments[k.Value].Parent) output.Add(k.Value);
        output.Reverse();
        return output;
    }

    /// <summary>May model token a attend to model token b?</summary>
    public bool Allowed(int a, int b)
    {
        if (b > a) return false;
        int sa = SegmentOf[a], sb = SegmentOf[b];
        if (sa == Header || sa == Tail || sb == Header) return true;
        if (sb == Tail) return false;
        return sb == sa || _ancestors[sa].Contains(sb);
    }

    /// <summary>Allowed(a, b) for all model tokens (L × L). For long inputs prefer Visible.</summary>
    public bool[,] TokenMask()
    {
        int L = InputIds.Count;
        var m = new bool[L, L];
        for (int a = 0; a < L; a++)
            for (int b = 0; b <= a; b++)
                m[a, b] = Allowed(a, b);
        return m;
    }

    /// <summary>A copy with ids appended as the tail (replacing any tail): it sees everything
    /// before it, and its positions continue after the furthest segment.</summary>
    public ModelView WithTail(IEnumerable<int> ids)
    {
        var tail = ids.ToList();
        int end = HeaderLength;
        foreach (var s in Segments) end = Math.Max(end, s.Position + s.Length);
        var inputIds = InputIds.Take(TailStart).Concat(tail).ToList();
        var positions = Positions.Take(TailStart).Concat(Enumerable.Range(end, tail.Count)).ToList();
        var segmentOf = SegmentOf.Take(TailStart).Concat(Enumerable.Repeat(Tail, tail.Count)).ToList();
        return new ModelView(inputIds, positions, segmentOf, Segments, HeaderLength, TailStart, _ancestors);
    }
}

/// <summary>Tree: a segment starts right after its nearest selected ancestor's span (siblings
/// share a start). Block: as Tree, plus gap × the segment's block index j (from its id), so
/// siblings start apart without depending on each other. Both depend on the ancestry and the
/// segment's own id alone.</summary>
public enum PositionScheme { Tree, Block }

public static class Model
{
    /// <summary>The view of the selected tokens (any order; duplicates ignored). The text of a token
    /// is text(t) (default: its cell 1), followed by separator, tokenized by tokenize.</summary>
    public static ModelView BuildView(StructuredDictionary sd, IEnumerable<BigInteger> tokens,
                                      Func<string, IList<int>> tokenize, IEnumerable<int>? header = null,
                                      Func<BigInteger, string>? text = null, string separator = "",
                                      PositionScheme positions = PositionScheme.Tree, int gap = 64)
    {
        if (gap < 0) throw new ArgumentException("gap must be >= 0");
        text ??= t => sd.Cell(t, 1)?.ToString() ?? "";
        var chosen = new HashSet<BigInteger>(tokens);
        foreach (var t in chosen)
            if (!sd.Contains(t)) throw new KeyNotFoundException($"{t} is not a token of this dictionary");
        var order = chosen.Count == 0 ? new List<BigInteger>() : sd.ReadingOrder().Where(chosen.Contains).ToList();

        var head = header?.ToList() ?? new List<int>();
        var ids = new List<int>(head);
        var segmentOf = Enumerable.Repeat(ModelView.Header, head.Count).ToList();
        var posList = Enumerable.Range(0, head.Count).ToList();
        var segments = new List<Segment>();
        var ancestors = new List<HashSet<int>>();
        var stack = new List<int>();
        foreach (var t in order)
        {
            while (stack.Count > 0 && !sd.IsAncestor(segments[stack[^1]].Token, t)) stack.RemoveAt(stack.Count - 1);
            int? parent = stack.Count > 0 ? stack[^1] : null;
            var toks = tokenize(text(t) + separator);
            int j = Ctg.BlockIndex(t);
            int pos = parent is null ? head.Count : segments[parent.Value].Position + segments[parent.Value].Length;
            if (positions == PositionScheme.Block) pos += gap * j;
            int i = segments.Count;
            segments.Add(new Segment(t, parent, ids.Count, toks.Count, pos, stack.Count,
                                     Address.Of(t).Depth - 1, j));
            ancestors.Add(new HashSet<int>(stack));
            ids.AddRange(toks);
            segmentOf.AddRange(Enumerable.Repeat(i, toks.Count));
            posList.AddRange(Enumerable.Range(pos, toks.Count));
            stack.Add(i);
        }
        return new ModelView(ids, posList, segmentOf, segments, head.Count, ids.Count, ancestors);
    }

    /// <summary>t's ancestors within its context and t's subtree, in reading order.</summary>
    public static List<BigInteger> Scope(StructuredDictionary sd, BigInteger t)
    {
        var up = new List<BigInteger>();
        for (var p = sd.Parent(t); p is not null; p = sd.Parent(p.Value)) up.Add(p.Value);
        up.Reverse();
        up.AddRange(sd.Subtree(t));
        return up;
    }

    /// <summary>t and its ancestors within its context, top first.</summary>
    public static List<BigInteger> Path(StructuredDictionary sd, BigInteger t)
    {
        var output = new List<BigInteger> { t };
        for (var p = sd.Parent(t); p is not null; p = sd.Parent(p.Value)) output.Add(p.Value);
        output.Reverse();
        return output;
    }
}
