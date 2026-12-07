using System.Numerics;
using System.Text;
using System.Text.RegularExpressions;

namespace Triordinal.StructuredDictionary;

/// <summary>A parsed document: its context in a StructuredDictionary, its tags and its attribute
/// index. Mirrors triordinal.structured_dictionary.html.HTMLDocument (Python).</summary>
public sealed class HtmlDocument
{
    internal HtmlDocument(StructuredDictionary sd, BigInteger root)
    {
        Sd = sd;
        Root = root;
        Tags[root] = "root";
    }

    public StructuredDictionary Sd { get; }
    public BigInteger Root { get; }
    public Dictionary<BigInteger, string> Tags { get; } = new();
    public Dictionary<(string Key, string Value), List<BigInteger>> Xref { get; } = new();

    public string Tag(BigInteger t) => Tags[t];

    public string? Text(BigInteger t) => (string?)Sd.Cell(t, HtmlFrontEnd.TextCell);

    /// <summary>The attributes of t as "name/value", in their order.</summary>
    public List<string> Attributes(BigInteger t)
    {
        var output = new List<string>();
        for (int e = HtmlFrontEnd.FirstAttributeCell; Sd.Cell(t, e) is string v; e++) output.Add(v);
        return output;
    }

    /// <summary>The document's tokens in reading order, the root first.</summary>
    public List<BigInteger> Tokens() => Sd.Subtree(Root);

    public List<BigInteger> FindByAttr(string key, string value) =>
        Xref.TryGetValue((key, value), out var ts) ? new List<BigInteger>(ts) : new List<BigInteger>();

    public List<BigInteger> FindByAttrKey(string key) =>
        Xref.Where(kv => kv.Key.Key == key).SelectMany(kv => kv.Value).ToList();

    public BigInteger? FindById(string value) =>
        Xref.TryGetValue(("id", value), out var ts) && ts.Count > 0 ? ts[0] : null;

    public List<BigInteger> FindByClass(string value) => FindByAttr("class", value);
}

/// <summary>
/// HTML front end: a port of Enis Olgac's Structured.Dictionary parser onto StructuredDictionary,
/// the same as triordinal.structured_dictionary.html (Python). Structural tags become tokens,
/// inline tags stay in the text, void tags are tokens without children, implicit closing as in the
/// original; text in cell 1, attributes as "name/value" in cells 2, 3, ….
/// </summary>
public static class HtmlFrontEnd
{
    public const int TextCell = 1;
    public const int FirstAttributeCell = 2;

    public static readonly HashSet<string> VoidElements = new()
    {
        "area", "base", "br", "col", "embed", "hr", "img", "input",
        "link", "meta", "param", "source", "track", "wbr",
    };

    public static readonly HashSet<string> InlineTags = new()
    {
        "strong", "b", "em", "i", "code", "kbd", "samp", "var",
        "s", "del", "strike", "ins", "u", "sup", "sub",
        "small", "mark", "cite", "q", "abbr", "span", "a",
        "time", "data", "dfn", "bdi", "bdo", "ruby", "rt", "rp",
    };

    /// <summary>Opening tag Y closes the open elements X at the top of the stack: Y → {X, …}.</summary>
    public static readonly Dictionary<string, HashSet<string>> ClosesOnOpen = new()
    {
        ["li"] = new() { "li" },
        ["dt"] = new() { "dt", "dd" },
        ["dd"] = new() { "dt", "dd" },
        ["p"] = new() { "p" },
        ["tr"] = new() { "tr", "th", "td" },
        ["td"] = new() { "td", "th" },
        ["th"] = new() { "td", "th" },
        ["thead"] = new() { "thead", "tbody", "tfoot" },
        ["tbody"] = new() { "thead", "tbody", "tfoot" },
        ["tfoot"] = new() { "thead", "tbody", "tfoot" },
        ["option"] = new() { "option" },
        ["optgroup"] = new() { "optgroup", "option" },
        ["head"] = new() { "head" },
        ["body"] = new() { "head" },
    };

    static readonly Regex Spaces = new(@"\s+");

    /// <summary>Lower case, white space collapsed.</summary>
    public static string NormalizeText(string text) => Spaces.Replace(text.ToLowerInvariant(), " ");

    /// <summary>Parse html into a new context of sd (a new dictionary if null); context is the
    /// context number (null: the next free one).</summary>
    public static HtmlDocument Parse(string html, StructuredDictionary? sd = null, int? context = null)
    {
        sd ??= new StructuredDictionary();
        var doc = new HtmlDocument(sd, sd.OpenContext(context));
        var stack = new List<(BigInteger Token, string Tag)> { (doc.Root, "root") };
        var text = new Dictionary<BigInteger, StringBuilder>();

        BigInteger Current() => stack[^1].Token;

        void Append(string s)
        {
            var t = Current();
            if (!text.TryGetValue(t, out var b)) text[t] = b = new StringBuilder();
            b.Append(s);
        }

        BigInteger New(string tag, IReadOnlyList<(string Name, string? Value)> attrs)
        {
            var t = sd.Add(Current());
            doc.Tags[t] = tag;
            int e = FirstAttributeCell;
            foreach (var (name, v) in attrs)
            {
                var value = v ?? "";
                sd.SetCell(t, e, $"{name}/{value}");
                if (!doc.Xref.TryGetValue((name, value), out var list)) doc.Xref[(name, value)] = list = new();
                list.Add(t);
                e++;
            }
            return t;
        }

        void StartTag(string tag, IReadOnlyList<(string Name, string? Value)> attrs)
        {
            if (InlineTags.Contains(tag)) { Append($"<{tag}>"); return; }
            if (VoidElements.Contains(tag)) { New(tag, attrs); return; }
            if (ClosesOnOpen.TryGetValue(tag, out var closeable))
                while (stack.Count > 1 && closeable.Contains(stack[^1].Tag)) stack.RemoveAt(stack.Count - 1);
            var t = New(tag, attrs);
            stack.Add((t, tag));
        }

        void EndTag(string tag)
        {
            if (InlineTags.Contains(tag)) { Append($"</{tag}>"); return; }
            if (VoidElements.Contains(tag)) return;
            for (int i = stack.Count - 1; i > 0; i--)
                if (stack[i].Tag == tag) { stack.RemoveRange(i, stack.Count - i); break; }
        }

        foreach (var ev in HtmlTokenizer.Tokenize(html))
        {
            switch (ev.Kind)
            {
                case HtmlEventKind.Start:
                    StartTag(ev.Text, ev.Attributes);
                    if (ev.SelfClosing) EndTag(ev.Text);        // as html.parser's handle_startendtag
                    break;
                case HtmlEventKind.End:
                    EndTag(ev.Text);
                    break;
                default:
                    var s = NormalizeText(ev.Text);
                    if (s.Length > 0) Append(s);
                    break;
            }
        }

        foreach (var (t, b) in text)
        {
            var s = b.ToString().Trim();
            if (s.Length > 0) sd.SetCell(t, TextCell, s);
        }
        return doc;
    }
}
