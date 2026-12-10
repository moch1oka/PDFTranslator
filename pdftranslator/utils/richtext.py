"""Inline styles (bold, italic, underline, strike, colour, super/subscript) of source lines
and translations.

OCR engines and LLMs that see the image return them as markdown (MinerU and the text layer
pipeline drop them). Storage:

* source: ``blk.text`` stays plain (every OCR clean-up rule works on plain text); the
  styles of each line are char ranges on ``LineInfo.styles`` (:func:`ranges_from_spans`);
* translation: markdown in ``blk.translation`` when ``blk.markup == 'md'`` (editable by
  hand); fit and render parse it with :func:`parse_markdown` into styled spans.

Markdown understood: ``**b**`` ``__b__`` ``*i*`` ``_i_`` ``***bi***`` ``~~strike~~``
``^sup^`` ``~sub~`` ``# heading`` (bold line), backslash escapes, `code` (plain) and the
HTML that OCR models emit: ``<b> <strong> <i> <em> <u> <ins> <s> <del> <strike> <sup> <sub>
<br> <mark>``, ``<span style="color:..; font-weight:bold; font-style:italic;
text-decoration:underline|line-through">`` and ``<font color="..">``. Parsed with the inline
parser of markdown-it-py (CommonMark emphasis rules), no block rules: list markers,
numbering and indentation stay plain text.

Translators get the styles as HTML (Google's ``translateHtml`` keeps the tags on the right
words, :func:`to_html` / :func:`from_html`) or markdown (LLMs).
"""
from __future__ import annotations

import difflib
import html as _html
import re
from dataclasses import dataclass, replace
from html.parser import HTMLParser
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = ['Style', 'Span', 'PLAIN', 'parse_markdown', 'to_markdown', 'to_plain', 'has_styles', 'merge_spans',
           'to_html', 'from_html', 'remap_styles', 'spans_from_chars', 'chars_from_spans', 'ranges_from_spans',
           'spans_from_ranges', 'uniform_style', 'Html']


@dataclass(frozen=True)
class Style:
    bold: bool = False
    italic: bool = False
    underline: bool = False
    strike: bool = False
    color: Optional[str] = None     # '#rrggbb'; None = the block's colour
    script: int = 0                 # 1 superscript, -1 subscript

    @property
    def plain(self) -> bool:
        return self == PLAIN

    def to_dict(self) -> Dict:
        d = {}
        for k, short in (('bold', 'b'), ('italic', 'i'), ('underline', 'u'), ('strike', 's')):
            if getattr(self, k):
                d[short] = 1
        if self.color:
            d['c'] = self.color
        if self.script:
            d['sup' if self.script > 0 else 'sub'] = 1
        return d

    @classmethod
    def from_dict(cls, d: Dict) -> 'Style':
        return cls(bold=bool(d.get('b')), italic=bool(d.get('i')), underline=bool(d.get('u')),
                   strike=bool(d.get('s')), color=_norm_color(d.get('c')),
                   script=1 if d.get('sup') else (-1 if d.get('sub') else 0))

    def rgb(self) -> Optional[Tuple[int, int, int]]:
        if not self.color:
            return None
        h = self.color.lstrip('#')
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


PLAIN = Style()


@dataclass
class Span:
    text: str
    style: Style = PLAIN

    def __repr__(self) -> str:
        return f'Span({self.text!r}{", " + str(self.style.to_dict()) if not self.style.plain else ""})'


class Html(str):
    """A translator input already in HTML (Google: send it unescaped)."""


# ---- colours -------------------------------------------------------------------------
_NAMED = {'black': '#000000', 'white': '#ffffff', 'red': '#ff0000', 'green': '#008000', 'blue': '#0000ff',
          'yellow': '#ffff00', 'orange': '#ffa500', 'purple': '#800080', 'magenta': '#ff00ff', 'fuchsia': '#ff00ff',
          'cyan': '#00ffff', 'aqua': '#00ffff', 'gray': '#808080', 'grey': '#808080', 'brown': '#a52a2a',
          'pink': '#ffc0cb', 'navy': '#000080', 'maroon': '#800000', 'olive': '#808000', 'teal': '#008080',
          'darkred': '#8b0000', 'darkblue': '#00008b', 'darkgreen': '#006400', 'crimson': '#dc143c'}


def _norm_color(c) -> Optional[str]:
    """
    >>> _norm_color('#C00'), _norm_color('rgb(255, 0, 10)'), _norm_color('Red'), _norm_color('bogus')
    ('#cc0000', '#ff000a', '#ff0000', None)
    """
    if not c:
        return None
    s = str(c).strip().lower()
    if s in _NAMED:
        return _NAMED[s]
    m = re.fullmatch(r'#?([0-9a-f]{3}|[0-9a-f]{6})', s)
    if m:
        h = m.group(1)
        return '#' + (''.join(ch * 2 for ch in h) if len(h) == 3 else h)
    m = re.fullmatch(r'rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*(?:,[^)]*)?\)', s)
    if m:
        return '#' + ''.join(f'{min(255, int(v)):02x}' for v in m.groups())
    return None


def _css(style_attr: str) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for part in (style_attr or '').split(';'):
        if ':' not in part:
            continue
        k, v = (x.strip().lower() for x in part.split(':', 1))
        if k == 'color' and _norm_color(v):
            out['color'] = _norm_color(v)
        elif k == 'font-weight' and (v in ('bold', 'bolder') or v.isdigit() and int(v) >= 600):
            out['bold'] = True
        elif k == 'font-style' and v in ('italic', 'oblique'):
            out['italic'] = True
        elif k in ('text-decoration', 'text-decoration-line'):
            if 'underline' in v:
                out['underline'] = True
            if 'line-through' in v:
                out['strike'] = True
        elif k == 'vertical-align' and v in ('super', 'sub'):
            out['script'] = 1 if v == 'super' else -1
    return out


_TAG_STYLE = {'b': {'bold': True}, 'strong': {'bold': True}, 'i': {'italic': True}, 'em': {'italic': True},
              'cite': {'italic': True}, 'u': {'underline': True}, 'ins': {'underline': True},
              's': {'strike': True}, 'del': {'strike': True}, 'strike': {'strike': True},
              'sup': {'script': 1}, 'sub': {'script': -1}, 'mark': {}, 'span': {}, 'font': {}, 'small': {},
              'big': {}, 'code': {}, 'kbd': {}, 'var': {'italic': True}}
_ATTR = re.compile(r'([\w:-]+)\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|([^\s>]+))')


def _tag_changes(tag: str, attrs: Dict[str, str]) -> Dict[str, object]:
    ch = dict(_TAG_STYLE.get(tag, {}))
    if attrs.get('style'):
        ch.update(_css(attrs['style']))
    if tag == 'font' and _norm_color(attrs.get('color')):
        ch['color'] = _norm_color(attrs.get('color'))
    return ch


class _StyleStack:
    def __init__(self, base: Style = PLAIN):
        self.base = base
        self.count = {'bold': 0, 'italic': 0, 'underline': 0, 'strike': 0}
        self.tags: List[Tuple[str, Dict[str, object]]] = []

    def push(self, tag: str, changes: Dict[str, object]) -> None:
        self.tags.append((tag, changes))

    def pop(self, tag: str) -> None:
        for k in range(len(self.tags) - 1, -1, -1):
            if self.tags[k][0] == tag:
                del self.tags[k]
                return

    def style(self) -> Style:
        s = {'bold': self.base.bold or self.count['bold'] > 0, 'italic': self.base.italic or self.count['italic'] > 0,
             'underline': self.base.underline or self.count['underline'] > 0,
             'strike': self.base.strike or self.count['strike'] > 0, 'color': self.base.color,
             'script': self.base.script}
        for _, ch in self.tags:
            for k, v in ch.items():
                if k in s:
                    s[k] = v
        return Style(**s)


# ---- markdown -> spans -------------------------------------------------------------------
_MD = None
_SCRIPT = re.compile(r'\^([^\s^]{1,12})\^|(?<!~)~([^\s~]{1,12})~(?!~)')
_HEADING = re.compile(r'^ {0,3}#{1,6}[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$')
_HTML_TAG = re.compile(r'<\s*(/?)\s*([a-zA-Z][\w-]*)([^>]*?)(/?)\s*>')


def _md():
    global _MD
    if _MD is None:
        from markdown_it import MarkdownIt
        _MD = MarkdownIt('commonmark', {'html': True}).enable('strikethrough')
    return _MD


def _text_with_scripts(text: str, st: Style, out: List[Span]) -> None:
    pos = 0
    for m in _SCRIPT.finditer(text):
        if m.start() > pos:
            out.append(Span(text[pos:m.start()], st))
        out.append(Span(m.group(1) or m.group(2), replace(st, script=1 if m.group(1) else -1)))
        pos = m.end()
    if pos < len(text):
        out.append(Span(text[pos:], st))


def _parse_line(line: str) -> List[Span]:
    base = PLAIN
    m = _HEADING.match(line)
    if m:
        line, base = m.group(1), Style(bold=True)
    tokens = _md().parseInline(line)
    stack = _StyleStack(base)
    out: List[Span] = []
    for tok in (tokens[0].children or []) if tokens else []:
        t = tok.type
        if t in ('text', 'text_special'):
            _text_with_scripts(tok.content, stack.style(), out)
        elif t == 'code_inline':
            out.append(Span(tok.content, stack.style()))
        elif t in ('softbreak', 'hardbreak'):
            out.append(Span('\n', PLAIN))
        elif t.endswith('_open') or t.endswith('_close'):
            key = {'strong': 'bold', 'em': 'italic', 's': 'strike'}.get(t.rsplit('_', 1)[0])
            if key:
                stack.count[key] += 1 if t.endswith('_open') else -1
        elif t == 'image':
            out.append(Span(tok.content or ''.join(c.content for c in tok.children or []), stack.style()))
        elif t == 'html_inline':
            hm = _HTML_TAG.fullmatch(tok.content.strip())
            if not hm:
                continue
            closing, tag, rest, selfclose = hm.group(1), hm.group(2).lower(), hm.group(3), hm.group(4)
            if tag == 'br':
                out.append(Span('\n', PLAIN))
            elif closing:
                stack.pop(tag)
            elif not selfclose:
                attrs = {a.lower(): (b or c or d) for a, b, c, d in _ATTR.findall(rest)}
                stack.push(tag, _tag_changes(tag, attrs))
    return out


def parse_markdown(text: str) -> List[Span]:
    """Styled spans of a markdown string (each line parsed on its own; ``'\\n'`` kept).

    >>> parse_markdown('The **left** *ventricle* is <u>big</u>')
    [Span('The '), Span('left', {'b': 1}), Span(' '), Span('ventricle', {'i': 1}), Span(' is '), Span('big', {'u': 1})]
    >>> parse_markdown('H~2~O, 10^6^ <span style="color:#c00">red</span> \\\\*not\\\\* 5 * 3')
    [Span('H'), Span('2', {'sub': 1}), Span('O, 10'), Span('6', {'sup': 1}), Span(' '), Span('red', {'c': '#cc0000'}), Span(' *not* 5 * 3')]
    >>> parse_markdown('# Unit 4\\nsnake_case_name and ***both***')
    [Span('Unit 4', {'b': 1}), Span('\\nsnake_case_name and '), Span('both', {'b': 1, 'i': 1})]
    """
    spans: List[Span] = []
    for i, line in enumerate((text or '').split('\n')):
        if i:
            spans.append(Span('\n'))
        spans.extend(_parse_line(line))
    return merge_spans(spans)


def merge_spans(spans: Sequence[Span]) -> List[Span]:
    """Join neighbours of the same style, drop empty ones; a newline takes no style."""
    out: List[Span] = []
    for s in spans:
        if not s.text:
            continue
        if out and out[-1].style == s.style:
            out[-1] = Span(out[-1].text + s.text, s.style)
        else:
            out.append(Span(s.text, s.style))
    return out


def to_plain(spans_or_md) -> str:
    if isinstance(spans_or_md, str):
        spans_or_md = parse_markdown(spans_or_md)
    return ''.join(s.text for s in spans_or_md)


def has_styles(spans: Sequence[Span]) -> bool:
    return any(not s.style.plain and s.text.strip() for s in spans)


def uniform_style(spans: Sequence[Span]) -> Optional[Style]:
    """The one style of every visible char, None when mixed or empty."""
    st = {s.style for s in spans if s.text.strip()}
    return next(iter(st)) if len(st) == 1 else None


# ---- spans -> markdown -------------------------------------------------------------------
def _esc(text: str) -> str:
    text = re.sub(r'([\\*_~^`])', r'\\\1', text)
    text = re.sub(r'<(?=[A-Za-z/!])', r'\\<', text)
    return text


def _wrap(core: str, st: Style, tags: bool) -> str:
    s = _esc(core)
    if st.script:
        s = (f'<sup>{s}</sup>' if st.script > 0 else f'<sub>{s}</sub>') if tags or ' ' in core else \
            (f'^{s}^' if st.script > 0 else f'~{s}~')
    if st.strike:
        s = f'<s>{s}</s>' if tags else f'~~{s}~~'
    if st.underline:
        s = f'<u>{s}</u>'
    if st.color:
        s = f'<span style="color:{st.color}">{s}</span>'
    if st.bold and st.italic:
        s = f'<b><i>{s}</i></b>' if tags else f'***{s}***'
    elif st.bold:
        s = f'<b>{s}</b>' if tags else f'**{s}**'
    elif st.italic:
        s = f'<i>{s}</i>' if tags else f'*{s}*'
    return s


def _line_md(spans: Sequence[Span], tags: bool) -> str:
    out = []
    for sp in spans:
        if sp.style.plain:
            out.append(_esc(sp.text))
            continue
        m = re.match(r'(\s*)(.*?)(\s*)$', sp.text, re.S)
        lead, core, trail = m.groups()
        out.append(_esc(lead) + (_wrap(core, sp.style, tags) if core else '') + _esc(trail))
    return ''.join(out)


def to_markdown(spans: Sequence[Span]) -> str:
    """Markdown of styled spans, round-trip safe with :func:`parse_markdown`: a line whose
    ``**``/``*`` would not parse back (``**(a)**b``) uses ``<b>``/``<i>`` tags instead.

    >>> to_markdown([Span('The '), Span('left', Style(bold=True)), Span(' side, '), Span('big', Style(italic=True))])
    'The **left** side, *big*'
    >>> s = [Span('(a)', Style(bold=True)), Span('b'), Span(' a', Style(italic=True)), Span('b', Style(bold=True))]
    >>> to_markdown(s)
    '<b>(a)</b>b <i>a</i><b>b</b>'
    >>> to_markdown([Span('5 * 3 = a_b ')])
    '5 \\\\* 3 = a\\\\_b '
    """
    lines: List[List[Span]] = [[]]
    for sp in merge_spans(spans):
        parts = sp.text.split('\n')
        for k, p in enumerate(parts):
            if k:
                lines.append([])
            if p:
                lines[-1].append(Span(p, sp.style))
    out = []
    for ln in lines:
        md = _line_md(ln, tags=False)
        if merge_spans(_parse_line(md)) != merge_spans(ln):
            md = _line_md(ln, tags=True)
        out.append(md)
    return '\n'.join(out)


# ---- spans <-> HTML (translators) --------------------------------------------------------
_NO_TR = '<span translate="no">Z{}</span>'


def to_html(spans: Sequence[Span]) -> Tuple[Html, List[List[Span]]]:
    """HTML for a translator that keeps tags in place. A word holding a super/subscript
    ("H₂O", "10⁶") is sent as an untranslatable placeholder: Google moves ``<sub>`` around
    and drops the base letters. Returns (html, placeholders).

    >>> h, ph = to_html(parse_markdown('The **left** side of (H~2~O) & 1 < 2'))
    >>> str(h), ph
    ('The <b>left</b> side of (<span translate="no">Z1</span>) &amp; 1 &lt; 2', [[Span('H'), Span('2', {'sub': 1}), Span('O')]])
    """
    spans = merge_spans(spans)
    # chars + styles, then cut out words that contain a script (without the punctuation
    # around them: the translator writes its own)
    chars = chars_from_spans(spans)
    text = ''.join(c for c, _ in chars)
    holders: List[List[Span]] = []
    out: List[Span] = []
    pos = 0
    for m in re.finditer(r'\S+', text):
        a, b = m.start(), m.end()
        if not any(chars[k][1].script for k in range(a, b)):
            continue
        while a < b and not (chars[a][0].isalnum() or chars[a][1].script):
            a += 1
        while b > a and not (chars[b - 1][0].isalnum() or chars[b - 1][1].script):
            b -= 1
        out.extend(spans_from_chars(chars[pos:a]))
        holders.append(spans_from_chars(chars[a:b]))
        out.append(Span('\x00%d\x00' % len(holders), PLAIN))
        pos = b
    out.extend(spans_from_chars(chars[pos:]))
    parts = []
    for sp in merge_spans(out):
        s = _html.escape(sp.text, quote=False).replace('\n', '<br>')
        s = re.sub('\x00(\\d+)\x00', lambda mm: _NO_TR.format(mm.group(1)), s)
        if not sp.style.plain:
            m = re.match(r'(\s*)(.*?)(\s*)$', s, re.S)
            lead, core, trail = m.groups()
            st = sp.style
            if core:
                if st.strike:
                    core = f'<del>{core}</del>'
                if st.underline:
                    core = f'<u>{core}</u>'
                if st.color:
                    core = f'<span style="color:{st.color}">{core}</span>'
                if st.italic:
                    core = f'<i>{core}</i>'
                if st.bold:
                    core = f'<b>{core}</b>'
            s = lead + core + trail
        parts.append(s)
    return Html(''.join(parts)), holders


class _HtmlSpans(HTMLParser):
    def __init__(self, holders):
        super().__init__(convert_charrefs=True)
        self.stack = _StyleStack()
        self.out: List[Span] = []
        self.holders = holders
        self.notr = 0

    def handle_starttag(self, tag, attrs):
        a = {k.lower(): (v or '') for k, v in attrs}
        if tag == 'br':
            self.out.append(Span('\n'))
            return
        if a.get('translate') == 'no' or 'notranslate' in a.get('class', ''):
            self.notr += 1
            self.stack.push(tag, {'_notr': True})
            return
        self.stack.push(tag, _tag_changes(tag, a))

    def handle_startendtag(self, tag, attrs):
        if tag == 'br':
            self.out.append(Span('\n'))

    def handle_endtag(self, tag):
        for k in range(len(self.stack.tags) - 1, -1, -1):
            if self.stack.tags[k][0] == tag:
                if self.stack.tags[k][1].get('_notr'):
                    self.notr -= 1
                del self.stack.tags[k]
                return

    def handle_data(self, data):
        if self.notr:
            m = re.fullmatch(r'\s*Z(\d+)\s*', data)
            if m and 0 < int(m.group(1)) <= len(self.holders):
                self.out.extend(self.holders[int(m.group(1)) - 1])
                return
        self.out.append(Span(data, self.stack.style()))


def _tidy_tag_spaces(h: str) -> str:
    """Google puts a space between a closing tag and the punctuation after it ("</b> .") and
    moves the space before a tag inside it ("và<del> bị</del>")."""
    tags = r'(?:b|i|u|del|s|span|strong|em)'
    h = re.sub(rf'(</{tags}>)\s+([.,;:!?%)\]»”’])', r'\1\2', h)
    h = re.sub(rf'([(\[«“‘])\s+(<{tags}\b[^>]*>)', r'\1\2', h)
    h = re.sub(rf'(?<=[^\s>])(<{tags}\b[^>]*>)\s+', r' \1', h)
    h = re.sub(rf'\s+(</{tags}>)(?=[^\s<.,;:!?%)\]])', r'\1 ', h)
    return h


def from_html(h: str, holders: Sequence[List[Span]] = ()) -> List[Span]:
    """Spans of a translator's HTML reply (placeholders put back).

    >>> h, ph = to_html(parse_markdown('Water is H~2~O.'))
    >>> to_markdown(from_html('Nước là <span translate="no">Z1</span> .', ph))
    'Nước là H~2~O.'
    >>> to_markdown(from_html('<b>Tâm thất trái</b> bị <i>giãn</i> và<del> bị gạch</del> nhé <span style="color:#c00000">vôi</span> .'))
    '**Tâm thất trái** bị *giãn* và ~~bị gạch~~ nhé <span style="color:#c00000">vôi</span>.'
    """
    p = _HtmlSpans(list(holders))
    p.feed(_tidy_tag_spaces(h or ''))
    p.close()
    return merge_spans(p.out)


# ---- per-char styles, ranges, alignment ---------------------------------------------------
def chars_from_spans(spans: Sequence[Span]) -> List[Tuple[str, Style]]:
    return [(c, s.style) for s in spans for c in s.text]


def spans_from_chars(chars: Sequence[Tuple[str, Style]]) -> List[Span]:
    return merge_spans([Span(c, st) for c, st in chars])


def ranges_from_spans(spans: Sequence[Span]) -> List[list]:
    """``[[start, end, style_dict], ...]`` of the styled parts (JSON form on a line).

    >>> ranges_from_spans(parse_markdown('a **bc** d'))
    [[2, 4, {'b': 1}]]
    """
    out, pos = [], 0
    for s in spans:
        if not s.style.plain:
            out.append([pos, pos + len(s.text), s.style.to_dict()])
        pos += len(s.text)
    return out


def spans_from_ranges(text: str, ranges) -> List[Span]:
    """
    >>> spans_from_ranges('a bc d', [[2, 4, {'b': 1}]])
    [Span('a '), Span('bc', {'b': 1}), Span(' d')]
    """
    st = [PLAIN] * len(text)
    for r in ranges or ():
        try:
            a, b, d = int(r[0]), int(r[1]), r[2]
        except (TypeError, ValueError, IndexError):
            continue
        sty = Style.from_dict(d or {})
        for k in range(max(0, a), min(len(text), b)):
            st[k] = sty
    return spans_from_chars(list(zip(text, st)))


def remap_styles(spans: Sequence[Span], new_text: str) -> List[Span]:
    """Carry the styles of ``spans`` onto ``new_text``, an edited version of their plain text
    (OCR clean-up, blank tokens, numbering kept): equal and replaced chars keep the style of
    the char they replace, inserted chars take the style of their left neighbour.

    >>> remap_styles(parse_markdown('lt is **ot** them'), 'It is of them')
    [Span('It is '), Span('of', {'b': 1}), Span(' them')]
    >>> remap_styles(parse_markdown('**so I** .... ..'), 'so I _____')
    [Span('so I', {'b': 1}), Span(' _____')]
    """
    chars = chars_from_spans(spans)
    old = ''.join(c for c, _ in chars)
    if old == new_text:
        return merge_spans(spans)
    olds = [st for _, st in chars]
    out: List[Style] = []
    sm = difflib.SequenceMatcher(None, old, new_text, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == 'equal':
            out.extend(olds[i1:i2])
        elif op == 'replace':
            if i2 - i1 == j2 - j1:   # char for char ("lt" -> "It")
                out.extend(olds[i1:i2])
            else:                    # rewritten ("H2O;" -> "_____"): the style most of it had
                seg = olds[i1:i2]
                out.extend([max(set(seg), key=seg.count)] * (j2 - j1))
        elif op == 'insert':
            left = out[-1] if out else (olds[i1] if i1 < len(olds) else PLAIN)
            out.extend([left] * (j2 - j1))
    # a space or newline only keeps a style shared by both its neighbours (no underline
    # running into the next word)
    for k, ch in enumerate(new_text):
        if ch.isspace():
            a = out[k - 1] if k else PLAIN
            b = out[k + 1] if k + 1 < len(out) else PLAIN
            out[k] = out[k] if a == b == out[k] else PLAIN
    return spans_from_chars(list(zip(new_text, out)))
