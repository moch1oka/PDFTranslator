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


_GARBAGE_CH = set('~^|')


def garbage_token(t: str) -> bool:
    """OCR of handwriting or specks: letters mixed with ~ _ ^, or several ~ ^ | marks.
    A fill-in blank ("______") is not garbage.

    >>> [garbage_token(t) for t in ('~h~.', '_gpt-', '~li"O~', '~', '______', "don't", 'well-known', '(Ap')]
    [True, True, True, True, False, False, False, False]
    """
    letters = any(c.isalpha() for c in t)
    if letters and any(c in '~_^' for c in t):
        return True
    return t.strip('.,;:') != '' and all(c in _GARBAGE_CH or c in '.,;:"' for c in t) and any(c in '~^' for c in t)


def drop_garbage(text: str) -> str:
    """Remove garbage tokens; a run of them (with short leftovers like "(Ap" between) becomes "…".

    >>> drop_garbage('She got up ~h~. _gpt- (Ap at 7.')
    'She got up … at 7.'
    >>> drop_garbage('Write ______ here.')
    'Write ______ here.'
    """
    toks = text.split(' ')
    bad = [garbage_token(t) for t in toks]
    for i in range(1, len(toks) - 1):  # a short token wedged between garbage
        if bad[i - 1] and bad[i + 1] and len(toks[i]) <= 3:
            bad[i] = True
    for i in range(1, len(toks)):  # a bracketed scrap right after garbage ("(Ap")
        if bad[i - 1] and not bad[i] and len(toks[i].strip('()[]')) <= 2 and not toks[i][:1].isalnum():
            bad[i] = True
    if not any(bad):
        return text
    out, prev = [], False
    for t, b in zip(toks, bad):
        if b:
            if not prev:
                out.append('…')
            prev = True
        else:
            out.append(t)
            prev = False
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


def fix_ocr_text(text: str, source_lang: str) -> str:
    out = _LEAD_JUNK.sub('', text or '')
    out = '\n'.join(drop_garbage(ln) for ln in out.split('\n'))
    if source_lang == 'English':
        for pat, rep in _EN_FIXES:
            out = pat.sub(rep, out)
    return out
