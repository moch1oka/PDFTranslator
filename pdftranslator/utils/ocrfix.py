"""Fix common OCR confusions before text goes to the translator (the stored source text is
not changed). Used for text read from images: a scan's hidden OCR layer (``pdf_hidden``)
and OCR results (``image``).

>>> fix_ocr_text('~ lt is reported that two people were', 'English')
'It is reported that two people were'
>>> fix_ocr_text("l'm sure lt's fine, but l think so.", 'English')
"I'm sure It's fine, but I think so."
>>> fix_ocr_text('the 1st lot', 'English'), fix_ocr_text('lt', 'Tiếng Việt')
('the 1st lot', 'lt')
>>> fix_ocr_text('| » The plan', 'English')
'The plan'
"""
from __future__ import annotations

import re
from typing import List

# a lone token of OCR'd specks / rules at the start of a line ('~', '|', '»', '_')
_LEAD_JUNK = re.compile(r'^(?:[~_|^`»«•·]+\s+)+')
_EN_FIXES = [
    (re.compile(r"(?<![\w'])lt(?=('s)?\b)"), 'It'),     # lt / lt's -> It / It's
    (re.compile(r"(?<![\w'])l(?=('m|'ve|'ll|'d)\b)"), 'I'),
    (re.compile(r"(?<![\w'])l(?=\s)"), 'I'),             # a lone 'l' word is 'I'
    (re.compile(r'(?<=\d, )[S5][O0](?=\s*(?:$|[,;)]))', re.M), '50'),   # "Units 47-48, SO" -> 50
    # "1/he/she/it", "we/you/1": the pronoun in a list of pronouns
    (re.compile(r'(?<![\w/])[1l](?=/(?:he|she|you|we|they)\b)'), 'I'),
    (re.compile(r'\b(he|she|you|we|they|it)/[1l](?![\w/])'), r'\1/I'),
    # "of" read as "ot" ("Descending branch (ot lateral ...)" became "hoặc")
    (re.compile(r'(?<![\w\'’])ot(?= [a-z])'), 'of'),
    # "t's" read as "f" ("Whafs", "thafs")
    (re.compile(r"\b([Ww]ha|[Tt]ha)fs\b"), r"\1t's"),
    # an ending glued to the word before it ("use-'s or-'"): "use -'s or -'"
    (re.compile(r"(?<=[a-z])-(?=['’](?:s\b|(?!\w))|s['’])"), ' -'),
    # the small-capital speaker "B:" read as "s:" / "8:" ("s: Let me have a look.")
    (re.compile(r'^[s8](?=: [A-Z])', re.M), 'B'),
]


_VOWELS = set('aeiouyAEIOUY')
_RARE_DOUBLES = re.compile(r'(jj|qq|vv|xx|ww|hh|kk|yy)', re.I)


def junk_word(w: str) -> bool:
    """A Latin token that does not look like a word: OCR garbage of a small label.

    >>> [junk_word(w) for w in ('ctrcinnilex', 'Thnflicojjc', 'fwncpl', 'hutneRitl', 'circumflex', 'ophthalmic',
    ...                         'lengths', 'artery', 'LV', 'Brachiocephalic')]
    [True, True, True, True, False, False, False, False, False, False]
    """
    if len(w) < 3 or w.isupper():
        return False   # abbreviations: LV, IVS, RCA
    if not any(c in _VOWELS for c in w) or _RARE_DOUBLES.search(w):
        return True
    lw = w.lower()
    # endings no English word has ('hutneritl', 'ortciy')
    if any(c.isupper() for c in w[1:]) or lw.endswith('iy') or (len(lw) > 3 and lw[-1] == 'l' and lw[-2] in 'bcdfgkmnptvz'):
        return True
    run = ''
    for c in w + 'a':
        if c.isalpha() and c not in _VOWELS:
            run += c.lower()
            continue
        if len(run) >= 6 or (len(run) >= 4 and 'h' not in run):  # 'phth', 'ngths' are English
            return True
        run = ''
    return False


def junk_count(text: str) -> int:
    """Number of junk-looking Latin words.

    >>> junk_count('Động mạch ctrcinnilex hutneRitl sau'), junk_count('Posterior circumflex humeral artery')
    (2, 0)
    """
    return sum(junk_word(w) for w in re.findall(r'[A-Za-z]+', text or ''))


# codes a label may hold: T1, L5, C2-C3, 4th, 2a, 10mm
_CODE = re.compile(r'^(?:[A-Z]{1,3}\d{1,3}|\d+(?:st|nd|rd|th|[a-z]|[A-Z]|mm|cm|ml)?)$')
_OK_CHARS = set("-'/().,:;%+&°’")


def bad_token(t: str, ascii_only: bool = True) -> bool:
    """A token of an OCR'd label that is not a word, a number or a code: letters mixed with
    digits ('P4t', 'a0O'), stray symbols ('enlargetr•.er', 'Ascendinå!' in English text), junk
    letters, or a lone lowercase letter ('t Left upper'). `ascii_only`: letters outside ASCII
    are symbols too (English).

    >>> [bad_token(t) for t in ('P4t', 'a0O', 'enlargetr•.er', 'Ascendinå!', 't', 'hutneRitl', 'berr.diaphrvn',
    ...                         "'A", 'El/')]
    [True, True, True, True, True, True, True, True, True]
    >>> [bad_token(t) for t in ('T12', '4th', 'lobe,', '(LAD)', 'a', 'Left', '122', 'C2-C3', "'Double", 'X', 'i.e.')]
    [False, False, False, False, False, False, False, False, False, False, False]
    """
    core = t.strip(_EDGE_PUNCT)
    if not core:
        return False
    # a speck read as a quote in front of a letter ("lobe 'A"), a slash glued to a word ("El/")
    if (t.rstrip('.,;:')[:1] in '\'"‘“`' and len(core) <= 2 and t.rstrip('.,;:')[-1:] not in '\'"’”') \
            or (core[:1] == '/' or core[-1:] == '/'):
        return True
    if all(_CODE.match(p) or p.isalpha() for p in core.split('-')) and not core.isalpha():
        return False
    if len(core) == 1:
        return core.islower() and core not in 'aio'
    if any(not ((c.isascii() or not ascii_only) and c.isalnum()) and c not in _OK_CHARS for c in core):
        return True
    if any(c.isdigit() for c in core) and any(c.isalpha() for c in core):
        return True
    # a dot inside a word ('berr.diaphrvn', 'Pulmor.ary'); 'i.e.', 'U.S.' have short parts
    if re.search(r'[A-Za-z]{3}\.[A-Za-z]|[A-Za-z]\.[A-Za-z]{3}', core):
        return True
    return core.isascii() and core.isalpha() and junk_word(core)


def reading_quality(text: str, ascii_only: bool = True) -> float:
    """Score of one OCR reading of a label: letters of clean words minus a penalty per bad
    token. Picks the better of two readings of the same line.

    >>> reading_quality('Right heart border') > reading_quality('iftight jorder')
    True
    >>> reading_quality('Left upper lobe.') > reading_quality("t Left upper 1092.")
    True
    """
    score = 0.0
    for t in (text or '').split():
        if bad_token(t, ascii_only):
            score -= 4
        else:
            score += sum(c.isalpha() for c in t)
    return score


def ocr_garbled(src: str, out: str, ascii_only: bool = True) -> bool:
    """An OCR'd label read so badly that drawing its translation would only put nonsense on
    the image: it has a bad token, or a word the translator copied as it was while it
    translated the rest (it did not know it: 'atrut', 'Descendil'). Such a label keeps its
    original pixels (a name the translator keeps, "Kerley B lines", then stays English too).

    >>> ocr_garbled('Toubk teat atrut enlargement', 'Toubk núm vú atrut phóng to')
    True
    >>> ocr_garbled('P4t lower', 'P4t thấp hơn'), ocr_garbled('Right lower lobe', 'Thùy dưới phải')
    (True, False)
    >>> ocr_garbled('Left anterior descending (LAD)', 'Động mạch liên thất trước (LAD)')
    False
    >>> ocr_garbled('over the quiet town.', 'over the quiet town.')
    False
    >>> ocr_garbled('Descendil aorta', 'Descendil động mạch chủ')
    True

    A two-letter scrap copied through is a misread too ("Medial arc um" for "Medial circum-"),
    unlike an English two-letter word a Vietnamese word happens to spell ("to", "an", "do"):

    >>> ocr_garbled('Medial arc um flex femoral artery', 'Cung giữa um gập động mạch đùi')
    True
    >>> ocr_garbled('Left to right', 'Trái to sang phải')
    False
    """
    toks = (src or '').split()
    if any(bad_token(t, ascii_only) for t in toks):
        return True
    words = {w.casefold() for w in re.findall(r'\w+', out or '')}
    cores = [c for c in (t.strip(_EDGE_PUNCT) for t in toks) if c.isalpha()]
    copied = [c.casefold() in words for c in cores]
    if all(copied):   # nothing translated (a name, a pass-through translator): not this test
        return False
    return any(k and not c.isupper() and (len(c) >= 3 or (len(c) == 2 and c.islower() and c not in _TWO))
               for c, k in zip(cores, copied))


def garbled_share(text: str) -> float:
    """Share of the words (blanks and bare numbers aside) that are OCR garbage: a line of
    handwriting read as print ("2 D.d 1 you ear h wltloJ:. t ey sa1 . h 'd7").

    >>> round(garbled_share("2 D.d 1 you ear h wltloJ:. . ..... t ey sa1 . h 'd7"), 2)
    0.7
    >>> garbled_share('1 Your friend lost some keys. You say: Have you found ........ ?')
    0.0
    """
    toks = [t for t in (text or '').split() if any(c.isalpha() for c in t)]
    if not toks:
        return 0.0
    bad = sum(garbage_token(t) or bad_token(t) for t in toks)
    return bad / len(toks)


#: English two-letter words (a Vietnamese translation may spell some of them: "to", "an")
_TWO = frozenset('am an as at be by do go he if in is it me my no of oh ok on or so to up us we'.split())

_EDGE_PUNCT = '()[]{}.,;:!?"\'-–—•·'


def _tokens(lines: List[str]) -> List[str]:
    return [t.strip(_EDGE_PUNCT) for t in ' '.join(lines).split() if t.strip(_EDGE_PUNCT)]


def _clean_word(t: str) -> bool:
    """Letters only (a hyphenated compound is fine), not junk."""
    return all(p.isalpha() for p in t.split('-')) and not junk_word(t)


def best_reading(readings: List[List[str]], known=frozenset()) -> int:
    """Pick between a label's current text (``readings[0]``) and fresh OCR readings of it.

    The current text stays unless it has a suspicious word: junk, or a word no other
    reading and no other text of the document (``known``, lower case) has ("humeral orrery").
    A replacement must be clean (letters only, no junk) with every word confirmed by
    another reading or ``known``; the one with the most letters wins.

    >>> r = [['Posterior', 'circumflex', 'humeral orrery'], ['Posterior', 'circumflex', 'humeral artery'],
    ...      ['Posterior', 'ctrcumflex', 'artery'], ['Posterior', 'circumflex', 'artery']]
    >>> best_reading(r, {'artery'})
    1
    >>> best_reading([['Anterior circumflex'], ['Antenor circumflex'], ['Antenor circumflex']], {'anterior'})
    0
    >>> best_reading([['Lateral', 'thoracic artery'], ['Lateral', 'thorac:c artery']], {'lateral'})
    0
    """
    bags = [[t.lower() for t in _tokens(r)] for r in readings]

    def confirmed(i, w):
        return w in known or any(w in b for j, b in enumerate(bags) if j != i)

    def suspicious(w):
        return not _clean_word(w) or not confirmed(0, w)

    if not bags[0] or not any(suspicious(w) for w in bags[0]):
        return 0
    cands = [i for i in range(1, len(bags)) if bags[i]
             and all(_clean_word(w) and confirmed(i, w) for w in bags[i])]
    if not cands:
        return 0
    return max(cands, key=lambda i: (sum(len(w) for w in bags[i]), -i))


def fix_suspicious_words(lines: List[str], readings: List[List[str]], known=frozenset(),
                         min_ratio: float = 0.5) -> List[str]:
    """Word-level repair of a label's lines: a suspicious word (junk, or seen in no reading
    and nowhere else in the document) becomes the most similar clean word of the fresh OCR
    ``readings`` or of ``known`` (similarity >= ``min_ratio``, length within 3). Lines and
    their order are kept; nothing is joined.

    >>> fix_suspicious_words(['Posterior', 'ctrcinnilex', 'hutneritl artery'],
    ...                      [['Posterior', 'ctrcuu:tflex'], ['Postcrior', 'circumflex', 'artery']],
    ...                      {'posterior', 'circumflex', 'humeral', 'artery'})
    ['Posterior', 'circumflex', 'humeral artery']
    >>> fix_suspicious_words(['humeral ortciy', 'Subscapular'], [['artery'], ['artery']], {'subscapular', 'thoracic'})
    ['humeral artery', 'Subscapular']

    A correct rare word is not "fixed" into one reading's misspelling:

    >>> fix_suspicious_words(['Brachiocephalic'], [['Brachiocephaiic'], ['Brachiocephalc']], {'brachial'})
    ['Brachiocephalic']
    """
    import difflib
    from collections import Counter
    votes = Counter(t.lower() for r in readings for t in {x for x in _tokens(r)})
    pool = {}
    for r in readings:  # a fresh reading's word counts once two readings agree on it
        for t in _tokens(r):
            if _clean_word(t) and len(t) >= 3 and votes[t.lower()] >= 2:
                pool.setdefault(t.lower(), t)
    for w in known:
        pool.setdefault(w, w)
    seen = set(votes) | set(known)

    def fix(m):
        t = m.group(0)
        core = t.strip(_EDGE_PUNCT)
        w = core.lower()
        if len(core) < 3 or core.isupper() or (_clean_word(core) and w in seen):
            return t
        # a real but rare word nobody else spelled: only a close match replaces it
        best, score = None, min_ratio if not _clean_word(core) else max(min_ratio, 0.65)
        for cand in pool:
            if abs(len(cand) - len(w)) > 3:
                continue
            # OCR garbles letters, rarely the length: 'ortciy' is 'artery', not 'thoracic'
            s = difflib.SequenceMatcher(None, w, cand).ratio() - 0.05 * abs(len(cand) - len(w))
            if s > score or (s == score and best is None):
                best, score = cand, s
        if best is None:
            return t
        rep = pool[best]
        rep = rep[0].upper() + rep[1:] if core[:1].isupper() else rep.lower()
        return t.replace(core, rep)
    return [re.sub(r'\S+', fix, ln) for ln in lines]


# a fill-in blank: a dotted leader (an OCR layer breaks it up: ".... .. ........") or a rule
_BLANK = re.compile(r'(?:\.|…)(?:[ \t]*(?:\.|…)){3,}|_{3,}')
BLANK_TOKEN = '_____'


#: placeholders tried in turn: a translator sometimes fills a blank in ("Ann _____ a lot of
#: money" -> "Ann đã tiêu rất nhiều tiền"), and another token usually survives
BLANK_TOKENS = (BLANK_TOKEN, '[...]', '__1__')
_TOKEN_OUT = re.compile(r'_{3,}|\[\s*(?:\.\s*\.\s*\.|…)\s*\]|__\d__')


def protect_blanks(text: str, token: str = BLANK_TOKEN):
    """Fill-in blanks -> one token the translators keep in place (a dotted leader is mangled
    or dropped: "They .... .. ...... very heavy" came back without its blank).
    Returns (text, originals) for :func:`restore_blanks`. Three dots ("did ... do") stay.

    >>> protect_blanks('so I .... .. . ......... her. (did ... do)')
    ('so I _____ her. (did ... do)', ['.... .. . .........'])
    >>> protect_blanks('so I ______ her.', '[...]')[0]
    'so I [...] her.'
    """
    blanks: List[str] = []

    def rep(m):
        blanks.append(m.group(0))
        return token
    return _BLANK.sub(rep, text), blanks


def count_blank_tokens(text: str) -> int:
    """Placeholders left in a translation.

    >>> count_blank_tokens('Bố tôi [...] tôi, […] và _____ hoặc __1__')
    4
    """
    return len(_TOKEN_OUT.findall(text or ''))


def restore_blanks(text: str, blanks: List[str]) -> str:
    """Put the blanks back in order, a dotted leader as one even run of dots.

    >>> restore_blanks('nên tôi _____ cô ấy.', ['.... .. . .........'])
    'nên tôi ................... cô ấy.'
    >>> restore_blanks('a ____ b _____ c', ['______'])
    'a ______ b _____ c'
    >>> restore_blanks('Bố tôi […] tôi.', ['........'])
    'Bố tôi ........ tôi.'
    """
    it = iter(blanks)

    def rep(m):
        b = next(it, None)
        if b is None:
            return m.group(0)
        return b if b.startswith('_') else '.' * max(6, min(60, len(b)))
    return _TOKEN_OUT.sub(rep, text) if blanks else text


_GARBAGE_CH = set('~^|')


def garbage_token(t: str) -> bool:
    """OCR of handwriting or specks: letters mixed with ~ _ ^, or several ~ ^ | marks.
    A fill-in blank ("______") is not garbage.

    >>> [garbage_token(t) for t in ('~h~.', '_gpt-', '~li"O~', '~', '______', "don't", 'well-known', '(Ap')]
    [True, True, True, True, False, False, False, False]
    >>> garbage_token('9~?..?..~?'), garbage_token('~5%'), garbage_token('~')
    (True, False, True)

    Handwriting read as letters glued to digits / symbols ("H9.0", "HO.(A", "c&", "QA.r"):

    >>> [garbage_token(t) for t in ('H9.0', 'HO.(A', 'c&', 'QA.r', 'e.g.', 'a.m.', 'T12', 'B&B', "it's")]
    [True, True, True, True, False, False, False, False, False]
    >>> [garbage_token(t) for t in ('hwyen)b', 'CQ-.f....', 't.h', 'i.e.', 'well-known.', '(see')]
    [True, True, True, False, False, False]
    >>> [garbage_token(t) for t in ('(do)ing', '(s)he', 'friend(s).', 'HO.(A', '(Ap')]
    [False, False, False, True, False]
    """
    letters = any(c.isalpha() for c in t)
    # an optional part in brackets: "(do)ing", "(s)he", "friend(s)"
    if re.fullmatch(r"(?:\([A-Za-z]{1,6}\)[a-z]+|[A-Za-z]+\([a-z]{1,3}\))[.,;:!?)]*", t):
        return False
    core = t.strip(_EDGE_PUNCT)
    if letters and core and not _CODE.match(core) and (
            (re.search(r'[&@$\\\[\]{}]', core) and not re.fullmatch(r'[A-Z]&[A-Z]', core))
            or re.search(r'\.\(|\)\.|[A-Z]\.[a-z]|\d\.[A-Za-z]|[A-Za-z]\d|\d[A-Za-z]'
                         r'|[A-Za-z][()][A-Za-z]|-\.|\.-|[A-Za-z],[A-Za-z]', core)
            # letters with a symbol no word has ("l,re.UA.¥14")
            or any(not c.isalnum() and c not in _OK_CHARS and c not in '!?"“”_~^' for c in core)
            # more punctuation than a word ever has ("!':Yl(.g.nt.")
            or (sum(not c.isalnum() for c in core) >= 3 and sum(not c.isalnum() for c in core) >= 0.35 * len(core)
                and not re.fullmatch(r'(?:[A-Za-z]\.){2,}[A-Za-z]?', core))
            or (re.fullmatch(r'[a-z]\.[a-z]', core) and not t.rstrip(',;:)?!').endswith('.'))):
        return True
    if letters and any(c in '~_^' for c in t):
        return True
    if any(c in '~^' for c in t) and not re.fullmatch(r'[~^]?\d+(?:[.,]\d+)?%?[.,;:]?', t):
        return t.strip('.,;:') != ''
    return t.strip('.,;:') != '' and all(c in _GARBAGE_CH or c in '.,;:"' for c in t) and any(c in '~^' for c in t)


def drop_garbage(text: str) -> str:
    """Remove garbage tokens. In a scanned exercise book garbage is a handwritten answer in a
    blank, so a run of them (with short leftovers like "(Ap" between) becomes a blank
    "........", or goes when a blank is right next to it already.

    >>> drop_garbage('She got up ~h~. _gpt- (Ap at 7.')
    'She got up ........ at 7.'
    >>> drop_garbage('Write ______ here.')
    'Write ______ here.'
    >>> drop_garbage('1 Where ...... cLUL ~ou ... go... ?')
    '1 Where ...... ... go... ?'
    >>> drop_garbage("I need ...... 9~?..?..~?. Thanks")
    'I need ...... Thanks'

    Leftovers between garbage and blanks go too ("No.)." with a stray bracket, "t.h"):

    >>> drop_garbage('He says: ..... No.). tn.~~ .... ~?. ..... t.h ~ .. fir.~t .. CQ-.f.... .......')
    'He says: ..... .......'
    >>> drop_garbage("I haven't decided yet. . J . .rr_i,gnt go. ... to __ l,re.UA.¥14 ..")
    "I haven't decided yet. . ........"

    A printed word after a blank stays: "It ...... ~h~ ...... later." / "... it."

    >>> drop_garbage('It .... ~h~ .... later.'), drop_garbage("I don't know. .. ~ij~ .... it.")
    ('It .... .... later.', "I don't know. .. .... it.")
    """
    toks = text.split(' ')
    bad = [garbage_token(t) for t in toks]
    blank = lambda t: bool(re.fullmatch(r'[.…]{3,}[.,;:?!]?|_{2,}[.,;:?!]?|\.{1,2}', t))  # noqa: E731

    def near(i, step):  # the next token that is not a blank, in that direction
        j = i + step
        while 0 <= j < len(toks) and blank(toks[j]):
            j += step
        return j if 0 <= j < len(toks) else None

    for _ in range(2):
        for i in range(len(toks)):
            if bad[i] or blank(toks[i]):
                continue
            p, n = near(i, -1), near(i, 1)
            bp, bn = p is not None and bad[p], n is not None and bad[n]
            core = toks[i].strip(_EDGE_PUNCT)
            # a short token wedged between garbage; a token with a stray bracket next to it
            imm_blank_l = i > 0 and blank(toks[i - 1])
            imm_blank_r = i + 1 < len(toks) and blank(toks[i + 1])
            if (bp and bn and len(toks[i]) <= 6) or \
                    ((bp or bn) and toks[i].count('(') != toks[i].count(')') and len(core) <= 3) or \
                    ((bp or bn) and len(core) == 1 and core.isalpha() and core not in 'aAI') or \
                    (len(core) <= 3 and core.isalpha() and ((bp and imm_blank_r) or (bn and imm_blank_l))
                     and n is not None):
                bad[i] = True
    for i in range(len(toks)):  # a junk word next to garbage ("cLUL ~ou" = "did you")
        core = toks[i].strip(_EDGE_PUNCT)
        if not bad[i] and core.isalpha() and junk_word(core) and \
                ((i and bad[i - 1]) or (i + 1 < len(toks) and bad[i + 1])):
            bad[i] = True
    for i in range(1, len(toks)):  # a bracketed scrap right after garbage ("(Ap")
        if bad[i - 1] and not bad[i] and len(toks[i].strip('()[]')) <= 2 and not toks[i][:1].isalnum():
            bad[i] = True
    if not any(bad):
        return text
    # a garbage run swallows the blanks around and inside it: one blank stays
    for i in range(len(toks)):
        if blank(toks[i]) and not bad[i]:
            p, n = near(i, -1), near(i, 1)
            if (p is not None and bad[p]) and (n is not None and bad[n]):
                bad[i] = True
    blank = lambda t: bool(re.fullmatch(r'[.…]{3,}[.,;:?!]?|_{3,}[.,;:?!]?', t))  # noqa: E731
    out, i = [], 0
    while i < len(toks):
        if not bad[i]:
            out.append(toks[i])
            i += 1
            continue
        j = i
        while j < len(toks) and bad[j]:
            j += 1
        if not ((out and blank(out[-1])) or (j < len(toks) and blank(toks[j]))):
            out.append('........')
        i = j
    return ' '.join(out)


def dominated_fixes(counts, min_len: int = 5, ratio: int = 10, min_count: int = 5) -> dict:
    """Misreads a scan's OCR layer repeats: a word one letter away from a word of the same
    length that the document uses ``ratio`` times as often ('drtery' x4 vs 'artery' x60).
    ``counts``: lower-case word -> count. Returns {misread: word}.

    >>> dominated_fixes({'artery': 60, 'drtery': 4, 'femoral': 9, 'humeral': 30, 'there': 3, 'these': 40})
    {'drtery': 'artery', 'there': 'these'}

    (so it is applied to figure labels only, where 'there' does not occur.)
    """
    by_len = {}
    for w, c in counts.items():
        if len(w) >= min_len:
            by_len.setdefault(len(w), []).append((w, c))
    out = {}
    for words in by_len.values():
        for w, c in words:
            best = None
            for v, cv in words:
                if cv >= max(min_count, ratio * c) and sum(a != b for a, b in zip(w, v)) == 1:
                    if best is None or cv > best[1]:
                        best = (v, cv)
            if best:
                out[w] = best[0]
    return out


def apply_word_map(text: str, fixes: dict) -> str:
    """Replace whole words by ``fixes`` (lower-case keys), keeping the case of the first letter.

    >>> apply_word_map('Femoral drtery, Drtery', {'drtery': 'artery'})
    'Femoral artery, Artery'
    """
    if not fixes:
        return text

    def rep(m):
        w = m.group(0)
        v = fixes.get(w.lower())
        if v is None:
            return w
        return v[0].upper() + v[1:] if w[0].isupper() else v
    return re.sub(r'[A-Za-z]+', rep, text)


# an arrow between two words read as "--1", "~", "->", "_." ("write --1 wrote", "see ~ saw",
# "Past simple _. Unit 6")
_ARROW = re.compile(r'(?<=\w) (?:-{1,2}[1l>]|~|[-=—]+>|_\.) (?=\w)|(?<=[\w.]) ?-\+ ?(?=\w)')


def fix_ocr_text(text: str, source_lang: str) -> str:
    """
    >>> fix_ocr_text('write --1 wrote', 'English'), fix_ocr_text('see ~ saw', 'English')
    ('write → wrote', 'see → saw')
    >>> fix_ocr_text('Past simple and past continuous _. Unit 6', 'English')
    'Past simple and past continuous → Unit 6'
    >>> fix_ocr_text('Horizontal long•axis', 'English')
    'Horizontal long-axis'
    >>> fix_ocr_text('~Additional exercises 16-18', 'English'), fix_ocr_text('_. Additional exercises 37-41', 'English')
    ('→ Additional exercises 16-18', '→ Additional exercises 37-41')
    >>> fix_ocr_text("it would be more natural to use-'s or-'. Use-'s or -s'.", 'English')
    "it would be more natural to use -'s or -'. Use -'s or -s'."
    >>> fix_ocr_text('s: Let me have a look.', 'English'), fix_ocr_text("It's 8: 30 now.", 'English')
    ('B: Let me have a look.', "It's 8: 30 now.")

    Slashes of a word-order exercise read as "I":

    >>> fix_ocr_text('1 Did you find (looking I for I you I the books I were)?', 'English')
    '1 Did you find (looking / for / you / the books / were)?'
    >>> fix_ocr_text("4 Unfortunately I didn't get (applied I I I the job I for).", 'English')
    "4 Unfortunately I didn't get (applied / I / the job / for)."
    >>> fix_ocr_text('(I think so)', 'English')
    '(I think so)'
    >>> fix_ocr_text('1 (ride I horse?) Have', 'English'), fix_ocr_text('(what I want?)', 'English')
    ('1 (ride / horse?) Have', '(what I want?)')

    ... and of a word list ("afraid / frightened / terrified OF ..."), not "so I think I can":

    >>> fix_ocr_text('afraid I frightened I terrified I scared OF ...', 'English')
    'afraid / frightened / terrified / scared OF ...'
    >>> fix_ocr_text('capable I incapable OF ...', 'English')
    'capable / incapable OF ...'
    >>> fix_ocr_text('Adjective + at I to I from I in I on I with I for', 'English')
    'Adjective + at / to / from / in / on / with / for'
    >>> fix_ocr_text('so I think I can do it, but I know', 'English')
    'so I think I can do it, but I know'
    >>> fix_ocr_text("afraid I frightened I scared OF ... () 'Yes, I'm terrified.' fond I proud OF ..", 'English')
    "afraid / frightened / scared OF ... () 'Yes, I'm terrified.' fond / proud OF .."
    >>> fix_ocr_text('good I bad I brilliant I better I hopeless etc. AT ...', 'English')
    'good / bad / brilliant / better / hopeless etc. AT ...'
    """
    out = _LEAD_JUNK.sub('', text or '')
    out = re.sub(r'(?<=[A-Za-z0-9])[•·](?=[A-Za-z0-9])', '-', out)   # a hyphen read as a dot
    out = _ARROW.sub(' → ', out)
    # an arrow glued to the first word of a line ("~Additional exercises")
    out = re.sub(r'(?m)^(?:~|_\.\s|-\+\s?)(?=[A-Z][a-z])', '→ ', out)
    out = '\n'.join(drop_garbage(ln) for ln in out.split('\n'))
    if source_lang == 'English':
        for pat, rep in _EN_FIXES:
            out = pat.sub(rep, out)
        out = '\n'.join(choice_slashes(ln) for ln in out.split('\n'))
        out = re.sub(r'\(([^()]*)\)', lambda m: '(' + _slashes_read_as_i(m.group(1)) + ')', out)
        out = '\n'.join(_list_slashes(ln) for ln in out.split('\n'))
    return out


#: words a pronoun "I" follows ("as I said", "what I want")
_CONJ = frozenset('as so if when that what because than and but or where how why who which while '
                  'until since before after though although whether can could do did am'.split())

_PREP_CAPS = re.compile(r'\b(?:OF|AT|TO|ON|WITH|FOR|IN|ABOUT|FROM|BY|INTO)\b')
_I_RUN = re.compile(r"(?<![\w'])[a-z][a-z'-]*(?: I [a-z][a-z'-]*)+(?![\w'])")


def _list_slashes(line: str) -> str:
    """'afraid I frightened I terrified' (a word list whose slashes the OCR read as "I"):
    single lower-case words on both sides of every "I", and either three or more of them or
    the list's head word in capitals after it ("capable I incapable OF ...")."""
    def rep(m):
        run = m.group(0)
        n = run.count(' I ')
        after = line[m.end():m.end() + 12]
        if n >= 3 or (n >= 1 and _PREP_CAPS.match(after.lstrip())):
            return run.replace(' I ', ' / ')
        return run
    # runs of single lower-case words joined by "I": "afraid I frightened I terrified"
    return _I_RUN.sub(rep, line)


# singular / plural forms an exercise asks to choose between
_FORM_PAIRS = [{'is', 'are'}, {'was', 'were'}, {"isn't", "aren't"}, {"wasn't", "weren't"}, {'does', 'do'},
               {"doesn't", "don't"}, {'has', 'have'}, {"hasn't", "haven't"}]
_PRON = r"(?:it|he|she|you|we|they|there|this|that|these|those)"


def choice_slashes(text: str) -> str:
    """The slash between two forms to choose from read as "I" ("doesn't I don't", "Does I Do",
    "want I wants", "it is I they are"; a crossed-out form read as "-are-"): "/" again, so
    the options are kept as options.

    >>> choice_slashes("2 The trousers you bought for me doesn't I don't fit me.")
    "2 The trousers you bought for me doesn't / don't fit me."
    >>> choice_slashes('1 Gymnastics is I -are- my favourite sport.'), choice_slashes('10 Does I Do the police know')
    ('1 Gymnastics is / are my favourite sport.', '10 Does / Do the police know')
    >>> choice_slashes('3 The police want I wants to interview'), choice_slashes('9 where it is I they are?')
    ('3 The police want / wants to interview', '9 where it is / they are?')
    >>> choice_slashes('Yes, I do. He is I think right.'), choice_slashes('so I want to go')
    ('Yes, I do. He is I think right.', 'so I want to go')
    >>> choice_slashes('4 Did I do it right?'), choice_slashes('5 Have I been there?')
    ('4 Did I do it right?', '5 Have I been there?')
    """
    if not re.match(r'\s*\d{1,2}\s', text or ''):
        return text

    def pair(a: str, b: str) -> bool:
        a, b = a.lower().replace('’', "'"), b.lower().replace('’', "'")
        return a != b and ({a, b} in _FORM_PAIRS or b in (a + 's', a + 'es') or a in (b + 's', b + 'es'))

    text = re.sub(rf"\b({_PRON} (\S+)) I -?({_PRON} (\S+?))-?(?=[\s.,?!]|$)",
                  lambda m: f'{m.group(1)} / {m.group(3)}' if pair(m.group(2), m.group(4)) else m.group(0),
                  text, flags=re.I)
    return re.sub(r"\b([A-Za-z]+(?:n['’]t)?) I -?([A-Za-z]+(?:n['’]t)?)-?(?![\w'’-])",
                  lambda m: f'{m.group(1)} / {m.group(2)}' if pair(m.group(1), m.group(2)) else m.group(0), text)


def _slashes_read_as_i(inner: str) -> str:
    """'looking I for I you' -> 'looking / for / you' when "I" stands between words at least
    twice; an "I" right after a slash is the pronoun ('applied I I I the job' -> 'applied / I /
    the job')."""
    toks = inner.split(' ')
    n_i = sum(t == 'I' for t in toks[1:-1])
    if n_i == 1 and inner.rstrip().endswith('?'):
        # an exercise prompt "(ride I horse?)", not "(as I said)" / "(what I want?)"
        k = toks.index('I', 1)
        # (the word after may be a name: "(be I California?)")
        if re.fullmatch(r'[a-z]+', toks[k - 1]) and toks[k - 1] not in _CONJ and re.match(r'[a-zA-Z]', toks[k + 1]):
            toks[k] = '/'
            return ' '.join(toks)
    if n_i < 2:
        return inner
    out = []
    for i, t in enumerate(toks):
        if t == 'I' and 0 < i < len(toks) - 1 and out and out[-1] != '/':
            out.append('/')
        else:
            out.append(t)
    return ' '.join(out) if out.count('/') >= 2 else inner
