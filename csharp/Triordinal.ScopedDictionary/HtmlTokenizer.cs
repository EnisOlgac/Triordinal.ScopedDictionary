using System.Net;

namespace Triordinal.ScopedDictionary;

internal enum HtmlEventKind { Start, End, Data }

/// <summary>A start tag (with attributes; a value is null for an attribute without one), an end
/// tag, or a piece of text.</summary>
internal sealed record HtmlEvent(HtmlEventKind Kind, string Text,
                               IReadOnlyList<(string Name, string? Value)> Attributes, bool SelfClosing);

/// <summary>
/// A small HTML tokenizer that gives the same events as Python's html.parser (convert_charrefs
/// on) for a complete document: text up to the next '&lt;' is one piece, with character
/// references decoded; tag and attribute names in lower case; comments, declarations and
/// processing instructions skipped; a '&lt;' that starts no markup is text; the content of script
/// and style is raw text. Checked against html.parser on the samples and 20,000 generated
/// documents (as a Python model with the same loops). Character references are decoded by
/// WebUtility.HtmlDecode, which may differ from Python's html.unescape on unusual references
/// (e.g. named references without ';').
/// </summary>
internal static class HtmlTokenizer
{
    const string WS = "\t\n\r\f ";

    static bool IsLetter(char c) => (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');

    static bool In(char c, string set) => set.IndexOf(c) >= 0;

    static bool At(string s, int i, string what) =>
        i + what.Length <= s.Length && string.CompareOrdinal(s, i, what, 0, what.Length) == 0;

    static readonly IReadOnlyList<(string, string?)> NoAttributes = Array.Empty<(string, string?)>();

    public static List<HtmlEvent> Tokenize(string s)
    {
        var output = new List<HtmlEvent>();
        int i = 0, n = s.Length;
        string? cdata = null;                                   // "script" / "style" while inside one
        while (i < n)
        {
            if (cdata is not null)
            {
                int j = i;
                while (true)
                {
                    j = s.IndexOf("</", j, StringComparison.Ordinal);
                    if (j < 0) { j = n; break; }
                    int k = j + 2 + cdata.Length;
                    if (k <= n && string.Compare(s, j + 2, cdata, 0, cdata.Length, StringComparison.OrdinalIgnoreCase) == 0
                        && (k >= n || In(s[k], WS + "/>")))
                        break;
                    j += 2;
                }
                if (i < j) output.Add(new HtmlEvent(HtmlEventKind.Data, s.Substring(i, j - i), NoAttributes, false));
                i = j;
                cdata = null;
                if (i >= n) break;
            }

            int next = s.IndexOf('<', i);
            if (next < 0) next = n;
            if (i < next)
                output.Add(new HtmlEvent(HtmlEventKind.Data, WebUtility.HtmlDecode(s.Substring(i, next - i)), NoAttributes, false));
            i = next;
            if (i >= n) break;

            // s[i] == '<'
            if (i + 1 < n && IsLetter(s[i + 1]))
            {
                int k = i + 1;
                while (k < n && !In(s[k], WS + "/>\0")) k++;
                string tag = s.Substring(i + 1, k - i - 1).ToLowerInvariant();
                var attrs = new List<(string, string?)>();
                while (true)
                {
                    while (k < n && (In(s[k], WS) || (s[k] == '/' && !(k + 1 < n && s[k + 1] == '>')))) k++;
                    if (k >= n || s[k] == '>' || (s[k] == '/' && k + 1 < n && s[k + 1] == '>')) break;
                    int a = k;
                    k++;
                    while (k < n && !In(s[k], WS + "/=>")) k++;
                    string name = s.Substring(a, k - a).ToLowerInvariant();
                    int b = k;
                    while (b < n && In(s[b], WS)) b++;
                    if (b < n && s[b] == '=')
                    {
                        b++;
                        while (b < n && In(s[b], WS)) b++;
                        string value;
                        if (b < n && (s[b] == '\'' || s[b] == '"'))
                        {
                            char q = s[b];
                            int e = s.IndexOf(q, b + 1);
                            if (e < 0) e = n;
                            value = s.Substring(b + 1, e - b - 1);
                            k = Math.Min(e + 1, n);
                        }
                        else
                        {
                            int e = b;
                            while (e < n && !In(s[e], WS + ">")) e++;
                            value = s.Substring(b, e - b);
                            k = e;
                        }
                        attrs.Add((name, WebUtility.HtmlDecode(value)));
                    }
                    else attrs.Add((name, null));
                }
                bool selfClosing = k < n && s[k] == '/';
                k = selfClosing ? k + 2 : k + 1;
                output.Add(new HtmlEvent(HtmlEventKind.Start, tag, attrs, selfClosing));
                if ((tag == "script" || tag == "style") && !selfClosing) cdata = tag;
                i = k;
            }
            else if (At(s, i, "</") && i + 2 < n && IsLetter(s[i + 2]))
            {
                int k = i + 2;
                while (k < n && !In(s[k], WS + "/>")) k++;
                string tag = s.Substring(i + 2, k - i - 2).ToLowerInvariant();
                int e = s.IndexOf('>', k);
                output.Add(new HtmlEvent(HtmlEventKind.End, tag, NoAttributes, false));
                i = e < 0 ? n : e + 1;
            }
            else if (At(s, i, "<!--"))
            {
                int e = s.IndexOf("-->", i + 4, StringComparison.Ordinal);
                i = e < 0 ? n : e + 3;
            }
            else if (At(s, i, "<?") || At(s, i, "<!"))
            {
                int e = s.IndexOf('>', i + 2);
                i = e < 0 ? n : e + 1;
            }
            else
            {
                output.Add(new HtmlEvent(HtmlEventKind.Data, "<", NoAttributes, false));
                i++;
            }
        }
        return output;
    }
}
