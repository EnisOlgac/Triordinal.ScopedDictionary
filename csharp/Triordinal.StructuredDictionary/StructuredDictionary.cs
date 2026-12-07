using System.Numerics;
using DirectedTrees;

namespace Triordinal.StructuredDictionary;

/// <summary>
/// Tokens with CTG ids, their structure kept by a Triordinal DTree. Mirrors
/// triordinal.structured_dictionary.dictionary (Python); see its docstring for the design.
/// A token's id is its birth address in the CTG and never changes; the DTree's root is the CTG
/// root 1, and contexts are its children 5, 85, 341, 5461, … (context numbers 0, 1, 2, 3, …).
/// </summary>
public sealed class StructuredDictionary
{
    sealed class Token
    {
        public Token(DNode node) { Node = node; }
        public DNode Node;
        public int Last;                                   // exponent of the last allocated child
        public readonly SortedDictionary<int, object?> Cells = new();
        public readonly Dictionary<string, object?> Defs = new();
    }

    readonly DirectedTrees.DTree _tree;     // qualified: Triordinal.DTree is also a namespace (EulerTree)
    readonly Dictionary<BigInteger, Token> _tokens = new();
    readonly Dictionary<BigInteger, int> _retired = new(); // deleted context -> its last exponent
    Token? _root;                                          // the CTG root 1
    int _rootLast;

    public StructuredDictionary(Positions positions = Positions.Rational)
    {
        _tree = new DirectedTrees.DTree("StructuredDictionary", positions);
    }

    Token Tok(BigInteger t) =>
        _tokens.TryGetValue(t, out var tok) ? tok : throw new KeyNotFoundException($"{t} is not a token of this dictionary");

    DNode? RootNode => _root?.Node;

    static BigInteger Id(DNode n) => BigInteger.Parse(n.Name);

    public bool Contains(BigInteger t) => _tokens.ContainsKey(t);

    /// <summary>Number of tokens, contexts included (the root 1 is not counted).</summary>
    public int Count => _tokens.Count;

    BigInteger Allocate(BigInteger parent, Token tok)
    {
        int v = Ctg.NextExponent(parent, tok.Last);
        tok.Last = v;
        return Ctg.ChildOf(parent, v);
    }

    // -- contexts ---------------------------------------------------------------------------------

    /// <summary>Open a context: the next free one, or the one with the given number
    /// (0 → 5, 1 → 85, 2 → 341, …). Equal numbers give equal ids in every instance.</summary>
    public BigInteger OpenContext(int? number = null)
    {
        int v;
        if (number is null) v = Ctg.NextExponent(Ctg.Root, _rootLast);
        else
        {
            if (number < 0) throw new ArgumentException("a context number is >= 0");
            v = Ctg.NextExponent(Ctg.Root);
            for (int i = 0; i < number; i++) v = Ctg.NextExponent(Ctg.Root, v);
        }
        var t = Ctg.ChildOf(Ctg.Root, v);
        if (_tokens.ContainsKey(t)) throw new ArgumentException($"context {t} is already open");
        DNode node;
        if (_root is null)
        {
            node = _tree.Insert(Ctg.Root.ToString(), t.ToString());
            _root = new Token(_tree.GetNode(Ctg.Root.ToString()));
        }
        else node = _tree.Insert(_root.Node, t.ToString());
        _rootLast = Math.Max(_rootLast, v);
        var tok = new Token(node);
        if (_retired.Remove(t, out var last)) tok.Last = last;   // a reopened context does not reuse old ids
        _tokens[t] = tok;
        return t;
    }

    /// <summary>The open contexts, in order.</summary>
    public List<BigInteger> Contexts => _root is null ? new() : _root.Node.Children.Select(Id).ToList();

    // -- adding tokens ----------------------------------------------------------------------------

    /// <summary>Add a token as the last child of parent; returns its id.</summary>
    public BigInteger Add(BigInteger parent, IDictionary<int, object?>? cells = null)
    {
        var p = Tok(parent);
        var t = Allocate(parent, p);
        _tokens[t] = new Token(_tree.Insert(p.Node, t.ToString()));
        SetCells(t, cells);
        return t;
    }

    /// <summary>Add a token directly after sibling (after its subtree), under the same parent.</summary>
    public BigInteger AddAfter(BigInteger sibling, IDictionary<int, object?>? cells = null)
    {
        var s = Tok(sibling);
        var parent = ParentForSibling(s);
        var t = Allocate(parent, _tokens[parent]);
        _tokens[t] = new Token(_tree.InsertAfter(s.Node, t.ToString()));
        SetCells(t, cells);
        return t;
    }

    /// <summary>Add a token directly before sibling, under the same parent.</summary>
    public BigInteger AddBefore(BigInteger sibling, IDictionary<int, object?>? cells = null)
    {
        var s = Tok(sibling);
        var parent = ParentForSibling(s);
        var t = Allocate(parent, _tokens[parent]);
        _tokens[t] = new Token(_tree.InsertBefore(s.Node, t.ToString()));
        SetCells(t, cells);
        return t;
    }

    BigInteger ParentForSibling(Token s)
    {
        if (s.Node.Parent is null || s.Node.Parent == RootNode)
            throw new ArgumentException("use OpenContext for contexts");
        return Id(s.Node.Parent);
    }

    void SetCells(BigInteger t, IDictionary<int, object?>? cells)
    {
        if (cells is null) return;
        foreach (var (e, value) in cells) SetCell(t, e, value);
    }

    // -- pillar cells -----------------------------------------------------------------------------

    /// <summary>Store value in cell e ≥ 1 of token t; returns the cell's integer 2^e t.</summary>
    public BigInteger SetCell(BigInteger t, int e, object? value)
    {
        var tok = Tok(t);
        var n = Ctg.Cell(t, e);
        tok.Cells[e] = value;
        return n;
    }

    public object? Cell(BigInteger t, int e, object? @default = null) =>
        Tok(t).Cells.TryGetValue(e, out var v) ? v : @default;

    /// <summary>The cells of token t: {cell integer 2^e t: value}, by e.</summary>
    public SortedDictionary<BigInteger, object?> Cells(BigInteger t)
    {
        var tok = Tok(t);
        var outd = new SortedDictionary<BigInteger, object?>();
        foreach (var (e, v) in tok.Cells) outd[Ctg.Cell(t, e)] = v;
        return outd;
    }

    /// <summary>The value of the cell with the integer n (even).</summary>
    public object? this[BigInteger n]
    {
        get
        {
            var (t, e) = Ctg.Decode(n);
            if (e == 0) throw new KeyNotFoundException($"{n} is a token, not a cell; use Cell(t, e)");
            return Tok(t).Cells.TryGetValue(e, out var v) ? v : throw new KeyNotFoundException(n.ToString());
        }
    }

    // -- definitions and inherited lookup -----------------------------------------------------------

    public void Define(BigInteger t, string name, object? value) => Tok(t).Defs[name] = value;

    public void Undefine(BigInteger t, string name)
    {
        if (!Tok(t).Defs.Remove(name)) throw new KeyNotFoundException(name);
    }

    /// <summary>The token, from t up through its current ancestors, whose definition of name
    /// Lookup returns; null if none.</summary>
    public BigInteger? DefinedAt(BigInteger t, string name)
    {
        for (DNode? node = Tok(t).Node; node is not null && node != RootNode; node = node.Parent)
        {
            var id = Id(node);
            if (_tokens[id].Defs.ContainsKey(name)) return id;
        }
        return null;
    }

    /// <summary>The value of name at the nearest token, from t up through its current ancestors,
    /// that defines it.</summary>
    public object? Lookup(BigInteger t, string name) =>
        TryLookup(t, name, out var v) ? v : throw new KeyNotFoundException(name);

    public bool TryLookup(BigInteger t, string name, out object? value)
    {
        var at = DefinedAt(t, name);
        if (at is null) { value = null; return false; }
        value = _tokens[at.Value].Defs[name];
        return true;
    }

    // -- structure --------------------------------------------------------------------------------

    /// <summary>The current parent; null for a context.</summary>
    public BigInteger? Parent(BigInteger t)
    {
        var up = Tok(t).Node.Parent;
        return up is null || up == RootNode ? null : Id(up);
    }

    /// <summary>The parent t was created under (from the id alone); null for a context.</summary>
    public BigInteger? BirthParent(BigInteger t)
    {
        Tok(t);
        var p = Ctg.ParentOf(t);
        return p == Ctg.Root ? null : p;
    }

    public List<BigInteger> Children(BigInteger t) => Tok(t).Node.Children.Select(Id).ToList();

    public BigInteger ContextOf(BigInteger t)
    {
        var node = Tok(t).Node;
        while (node.Parent != RootNode) node = node.Parent!;
        return Id(node);
    }

    /// <summary>Depth below its context (a context has depth 0).</summary>
    public int Depth(BigInteger t) => _tree.Depth(Tok(t).Node) - 1;

    /// <summary>u is a proper ancestor of v in the current structure.</summary>
    public bool IsAncestor(BigInteger u, BigInteger v) => _tree.CanReach(Tok(u).Node, Tok(v).Node);

    /// <summary>The deepest common ancestor-or-self of the tokens; null if they lie in different
    /// contexts. Sort by Q1, then climb from the first until its block holds the last.</summary>
    public BigInteger? CommonAncestor(IEnumerable<BigInteger> tokens)
    {
        var nodes = tokens.Select(t => Tok(t).Node).ToList();
        if (nodes.Count == 0) throw new ArgumentException("CommonAncestor needs at least one token");
        var members = _tree.VMin(nodes).Members;                   // in Q1 order
        var first = _tree.GetNode(members[0]);
        var last = _tree.GetNode(members[^1]);
        var u = first;
        while (u != last && !_tree.CanReach(u, last)) u = u.Parent!;
        return u == RootNode ? null : Id(u);
    }

    /// <summary>t and its descendants, in reading order (Q1).</summary>
    public List<BigInteger> Subtree(BigInteger t) => _tree.Subtree(Tok(t).Node).Select(BigInteger.Parse).ToList();

    /// <summary>All tokens in reading order (Q1).</summary>
    public List<BigInteger> ReadingOrder() =>
        _tree.Q1.Where(n => n != Ctg.Root.ToString()).Select(BigInteger.Parse).ToList();

    // -- changes ----------------------------------------------------------------------------------

    /// <summary>Move t with its subtree under newParent, as its last child. Ids do not change.</summary>
    public void Move(BigInteger t, BigInteger newParent)
    {
        var tok = Tok(t);
        var p = Tok(newParent);
        if (tok.Node.Parent == RootNode) throw new ArgumentException("a context cannot be moved");
        if (t == newParent || _tree.CanReach(tok.Node, p.Node))     // DTree would throw InvalidOperationException
            throw new ArgumentException("newParent lies inside the subtree being moved");
        _tree.CutNPaste(tok.Node, p.Node);
    }

    /// <summary>Remove t and its subtree; returns the removed ids in reading order. Ids are not
    /// reused.</summary>
    public List<BigInteger> Delete(BigInteger t)
    {
        var tok = Tok(t);
        if (tok.Node.Parent == RootNode) _retired[t] = tok.Last;
        var removed = _tree.DeleteSubtree(tok.Node).Select(BigInteger.Parse).ToList();
        foreach (var r in removed) _tokens.Remove(r);
        return removed;
    }

    public override string ToString() =>
        $"StructuredDictionary({Count} tokens, contexts [{string.Join(", ", Contexts)}])";
}
