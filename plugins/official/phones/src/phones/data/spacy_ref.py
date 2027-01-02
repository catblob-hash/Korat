"""The reference for tokenize.rs: spaCy's own regular expressions (read from char_classes.py, never run) under Python's re, and the
steps of spacy/tokenizer.pyx (explosion/spaCy, MIT) transcribed. Only for checks.

    python3 -I spacy_ref.py SOURCES < texts.jsonl > tokens.jsonl        (a text: a JSON string; tokens: [[text, space], ..])
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pack

SRC = sys.argv[1]
C = pack.constants(os.path.join(SRC, "spacy/spacy/lang/char_classes.py"))
A, AL, AU, Q, H = C["ALPHA"], C["ALPHA_LOWER"], C["ALPHA_UPPER"], C["CONCAT_QUOTES"], C["HYPHENS"]
ELLIPSES = [r"\.\.+", "…"]
ICONS = ["[" + C["_other_symbols"] + "]"]
PREFIXES = ["§", "%", "=", "—", "–", r"\+(?![0-9])"] + C["LIST_PUNCT"] + ELLIPSES + C["LIST_QUOTES"] + C["LIST_CURRENCY"] + ICONS
SUFFIXES = C["LIST_PUNCT"] + ELLIPSES + C["LIST_QUOTES"] + ICONS + ["'s", "'S", "’s", "’S", "—", "–"] + [
    r"(?<=[0-9])\+", r"(?<=°[FfCcKk])\.", r"(?<=[0-9])(?:%s)" % C["CURRENCY"], r"(?<=[0-9])(?:%s)" % C["UNITS"],
    r"(?<=[0-9{al}{e}{p}(?:{q})])\.".format(al=AL, e=r"%²\-\+", q=Q, p=C["PUNCT"]), r"(?<=[{au}][{au}])\.".format(au=AU)]
INFIXES = ELLIPSES + ICONS + [
    r"(?<=[0-9])[+\-\*^](?=[0-9-])", r"(?<=[{al}{q}])\.(?=[{au}{q}])".format(al=AL, au=AU, q=Q), r"(?<=[{a}]),(?=[{a}])".format(a=A),
    r"(?<=[{a}0-9])(?:{h})(?=[{a}])".format(a=A, h=H), r"(?<=[{a}0-9])[:<>=/](?=[{a}])".format(a=A)]
prefix_re = re.compile("|".join("^" + p for p in PREFIXES if p.strip()))
suffix_re = re.compile("|".join(p + "$" for p in SUFFIXES if p.strip()))
infix_re = re.compile("|".join(p for p in INFIXES if p.strip()))
URL = re.compile(
    r"^(?:(?:[\w\+\-\.]{2,})://)?(?:\S+(?::\S*)?@)?(?:(?!(?:10|127)(?:\.\d{1,3}){3})(?!(?:169\.254|192\.168)(?:\.\d{1,3}){2})"
    r"(?!172\.(?:1[6-9]|2\d|3[0-1])(?:\.\d{1,3}){2})(?:[1-9]\d?|1\d\d|2[01]\d|22[0-3])(?:\.(?:1?\d{1,2}|2[0-4]\d|25[0-5])){2}"
    r"(?:\.(?:[1-9]\d?|1\d\d|2[0-4]\d|25[0-4]))|(?:(?:[A-Za-z0-9\u00a1-\uffff][A-Za-z0-9\u00a1-\uffff_-]{0,62})?[A-Za-z0-9\u00a1-\uffff]\.)+"
    r"(?:[" + AL + r"]{2,63}))(?::\d{2,5})?(?:[/?#]\S*)?$")
SPECIAL = pack.exceptions(SRC)


def find_prefix(s):
    m = prefix_re.search(s)
    return m.end() - m.start() if m else 0


def find_suffix(s):
    m = suffix_re.search(s)
    return m.end() - m.start() if m else 0


def affixes(span, special):
    if span in special:
        return list(special[span])
    prefixes, suffixes, string, last = [], [], span, None
    while string and len(string) != last:
        if string in special:
            break
        last = len(string)
        pre = find_prefix(string)
        if pre:
            minus = string[pre:]
            if minus and minus in special:
                prefixes.append(string[:pre])
                string = minus
                break
        suf = find_suffix(string[pre:])
        if suf:
            minus = string[:-suf]
            if minus and minus in special:
                suffixes.append(string[-suf:])
                string = minus
                break
        if pre and suf and pre + suf <= len(string):
            prefixes.append(string[:pre])
            suffixes.append(string[-suf:])
            string = string[pre:-suf]
        elif pre:
            prefixes.append(string[:pre])
            string = string[pre:]
        elif suf:
            suffixes.append(string[-suf:])
            string = string[:-suf]
    out = list(prefixes)
    if string:
        if string in special:
            out += special[string]
        elif URL.match(string):
            out.append(string)
        else:
            start = 0
            for m in infix_re.finditer(string):
                if m.start() == 0:
                    continue
                if m.start() != start:
                    out.append(string[start:m.start()])
                out.append(m.group())
                start = m.end()
            if string[start:]:
                out.append(string[start:])
    return out + suffixes[::-1]


def tokenize_affixes(string, special):
    doc = []
    if not string:
        return doc
    start, in_ws = 0, string[0].isspace()

    def one(span, ws):
        doc.extend([t, False] for t in ([span] if ws else affixes(span, special)))
    for i, uc in enumerate(string):
        if uc.isspace() != in_ws:
            if start < i:
                one(string[start:i], in_ws)
            if uc == " ":
                doc[-1][1] = True
                start = i + 1
            else:
                start = i
            in_ws = not in_ws
    if start < len(string):
        one(string[start:], in_ws)
        doc[-1][1] = string[-1] == " " and not in_ws
    return doc


MATCHER = [([t for t, _ in tokenize_affixes(w, {})], w) for w in SPECIAL if find_prefix(w) or infix_re.search(w) or find_suffix(w)]


def tokenize(string):
    doc = tokenize_affixes(string, SPECIAL)
    words = [t for t, _ in doc]
    spans = [(i, i + len(p)) for p, _ in MATCHER for i in range(len(words)) if words[i:i + len(p)] == p]
    spans.sort(key=lambda s: (-(s[1] - s[0]), s[0]))
    seen, at = set(), {}
    for a, b in spans:
        if a not in seen and b - 1 not in seen:
            at[a] = b
        seen.update(range(a, b))
    out, i = [], 0
    while i < len(doc):
        if i in at:
            b = at[i]
            text = "".join(t + (" " if s else "") for t, s in doc[i:b - 1]) + doc[b - 1][0]
            if text in SPECIAL:
                got = [[t, False] for t in SPECIAL[text]]
                got[-1][1] = doc[b - 1][1]
                out += got
            else:
                out += doc[i:b]
            i = b
        else:
            out.append(doc[i])
            i += 1
    return out


if __name__ == "__main__":
    for line in sys.stdin:
        print(json.dumps(tokenize(json.loads(line)), ensure_ascii=False))
