"""The reference the Rust code of this folder is checked against: misaki 0.9.4's logic (github.com/hexgrad/misaki, Apache-2.0,
misaki/{en,zh,zh_frontend,tone_sandhi,transcription}.py) and the splitting of kokoro/pipeline.py (Apache-2.0), transcribed with
the Python standard library alone, on the published dictionaries themselves (not on the packed ones). One table is not misaki's: for 1.1
it loads pypinyin-dict's large_pinyin, and CC-CEDICT (CC BY-SA 4.0) is in that; here it is pack.py's `large`, as in the program.

What misaki takes from spaCy (tokens and tags) is fed in, as the Rust side made it. The words of numbers (num2words there) are
written anew here from that library's documented behaviour. jieba (MIT), pypinyin (MIT), pinyin-to-ipa (MIT) and cn2an (MIT)
are transcribed too, without the paths misaki does not take.

    python3 -I misaki_ref.py SOURCES < cases.jsonl > answers.jsonl

SOURCES: the folder with the fetched originals, as pack.py wants it. The cases are what the Rust side wrote (tests.rs, `answers`):
{"lang": "a|b|z|1", "text": .., "tokens": [[text, tag, space, start, another word it is said as], ..]
for each line, "hook": true if the made-up fallback
below was asked for unknown words, false if they are silent}. An answer: the pieces, each
[text, phonemes, [[word, phonemes, space], ..]].
"""
import json
import math
import os
import re
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------- numbers in words (documented behaviour of num2words, own code)

SMALL = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
         "eighteen nineteen").split()
TENS = "- - twenty thirty forty fifty sixty seventy eighty ninety".split()
BIG = ("- thousand million billion trillion quadrillion quintillion sextillion septillion octillion nonillion decillion "
       "undecillion duodecillion tredecillion quattuordecillion quindecillion sexdecillion septendecillion octodecillion "
       "novemdecillion vigintillion").split()
ORD = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth", "twelve": "twelfth"}


def below_thousand(n):
    if n >= 100:
        rest = n % 100
        return SMALL[n // 100] + " hundred" + (" and " + below_thousand(rest) if rest else "")
    if n >= 20:
        return TENS[n // 10] + ("-" + SMALL[n % 10] if n % 10 else "")
    return SMALL[n]


def cardinal(n):
    if n < 0:
        return "minus " + cardinal(-n)
    if n < 1000:
        return below_thousand(n)
    groups = []
    while n:
        groups.append(n % 1000)
        n //= 1000
    if len(groups) > len(BIG):
        raise OverflowError(n)
    out = ""
    for i in reversed(range(len(groups))):
        g = groups[i]
        if not g:
            continue
        words = below_thousand(g) + (" " + BIG[i] if i else "")
        # (the last group joins with "and" where it has no hundreds of its own, else with a comma)
        out += words if not out else (" and " if i == 0 and g < 100 else ", ") + words
    return out


def ordinal(n):
    head = cardinal(n)
    cut = max(head.rfind(" "), head.rfind("-")) + 1
    last = head[cut:]
    if last in ORD:
        last = ORD[last]
    elif last.endswith("y"):
        last = last[:-1] + "ieth"
    else:
        last += "th"
    return head[:cut] + last


def year(n):
    first, second = divmod(n, 100)
    if not first or (first % 10 == 0 and second < 10):     # 12, 1005, 2000: as any number
        return cardinal(n)
    if second < 10:
        return cardinal(first) + (" oh-" + SMALL[second] if second else " hundred")
    return cardinal(first) + " " + cardinal(second)


def floating(x):
    from decimal import Decimal
    s = format(Decimal(repr(x)), "f")
    whole, _, rest = s.partition(".")
    return cardinal(int(whole)) + " point " + " ".join(SMALL[int(c)] for c in (rest or "0"))


# ---------------------------------------------------------------- misaki/en.py


class Tok:
    def __init__(self, text, tag, whitespace, **k):
        self.text, self.tag, self.whitespace = text, tag, whitespace
        self.phonemes = k.get("phonemes")
        self.is_head = k.get("is_head", True)
        self.alias = k.get("alias")
        self.stress = k.get("stress")
        self.currency = k.get("currency")
        self.num_flags = k.get("num_flags", "")
        self.prespace = k.get("prespace", False)
        self.rating = k.get("rating")


def merge_tokens(tokens, unk=None):
    stress = {t.stress for t in tokens if t.stress is not None}
    currency = {t.currency for t in tokens if t.currency is not None}
    if unk is None:
        phonemes = None
    else:
        phonemes = ""
        for t in tokens:
            if t.prespace and phonemes and not phonemes[-1].isspace() and t.phonemes:
                phonemes += " "
            phonemes += unk if t.phonemes is None else t.phonemes
    return Tok("".join(t.text + t.whitespace for t in tokens[:-1]) + tokens[-1].text,
               max(tokens, key=lambda t: sum(1 if c == c.lower() else 2 for c in t.text)).tag, tokens[-1].whitespace,
               phonemes=phonemes, is_head=tokens[0].is_head, stress=list(stress)[0] if len(stress) == 1 else None,
               currency=max(currency) if currency else None, num_flags="".join(sorted({c for t in tokens for c in t.num_flags})),
               prespace=tokens[0].prespace)


DIPHTHONGS = frozenset("AIOQWYʤʧ")
SUBTOKEN_JUNKS = frozenset("',-._‘’/")
PUNCTS = frozenset(';:,.!?—…"“”')
NON_QUOTE_PUNCTS = frozenset(p for p in PUNCTS if p not in '"“”')
PUNCT_TAGS = frozenset([".", ",", "-LRB-", "-RRB-", "``", '""', "''", ":", "$", "#", "NFP"])
PUNCT_TAG_PHONEMES = {"-LRB-": "(", "-RRB-": ")", "``": "“", '""': "”", "''": "”"}
LEXICON_ORDS = [39, 45, *range(65, 91), *range(97, 123)]
CONSONANTS = frozenset("bdfhjklmnpstvwzðŋɡɹɾʃʒʤʧθ")
US_TAUS = frozenset("AIOWYiuæɑəɛɪɹʊʌ")
CURRENCIES = {"$": ("dollar", "cent"), "£": ("pound", "pence"), "€": ("euro", "cent")}
ORDINALS = frozenset(["st", "nd", "rd", "th"])
ADD_SYMBOLS = {".": "dot", "/": "slash"}
SYMBOLS = {"%": "percent", "&": "and", "+": "plus", "@": "at"}
SECONDARY, PRIMARY = "ˌ", "ˈ"
STRESSES = "ˌˈ"
VOWELS = frozenset("AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻ")


def stress_weight(ps):
    return sum(2 if c in DIPHTHONGS else 1 for c in ps) if ps else 0


def is_letter(c):
    return unicodedata.category(c)[0] == "L"


def subtokenize(word):
    """The regular expression of misaki's subtokenize, by hand (it needs the regex module's \\p{..})."""
    q = "'‘’"
    out, p, n = [], 0, len(word)
    lu = lambda i: i < n and unicodedata.category(word[i]) == "Lu"
    ll = lambda i: i < n and unicodedata.category(word[i]) == "Ll"
    let = lambda i: i < n and is_letter(word[i])
    dig = lambda i: i < n and unicodedata.category(word[i]) == "Nd"

    def number(i):
        j = i
        while True:
            if dig(j):
                j += 1
            elif j < n and word[j] in ",." and dig(j + 1):
                j += 2
            else:
                return j if j > i else None

    def camel(i):
        a = i
        while True:
            b = a
            while True:
                if ll(b) and lu(b + 1):
                    return b + 1
                if b < n and word[b] in q and let(b + 1):
                    b += 2
                else:
                    break
            if not let(a):
                return None
            a += 1

    while p < n:
        e = None
        if p == 0 and word[0] in q:
            e = p
            while e < n and word[e] in q:
                e += 1
        elif lu(p) and lu(p + 1) and ll(p + 2):
            e = p + 1
        else:
            if p == 0 and word[0] == "-":
                e = number(1)
            e = e or number(p)
            if e is None and word[p] in "-_":
                e = p
                while e < n and word[e] in "-_":
                    e += 1
            if e is None and word[p] in q:
                e = p
                while e < n and word[e] in q:
                    e += 1
                if e - p < 2 and e != n:
                    e = None
            if e is None:
                e = camel(p)
            if e is None and let(p):
                e = p
                while let(e):
                    e += 1
                while e < n and word[e] in q and let(e + 1):
                    e += 2
            if e is None and word[p] not in q:
                e = p + 1
        if e is None:
            p += 1
            continue
        out.append(word[p:e])
        p = e
    return out


def apply_stress(ps, stress):
    def restress(ps):
        ips = list(enumerate(ps))
        stresses = {i: next(j for j, v in ips[i:] if v in VOWELS) for i, p in ips if p in STRESSES}
        for i, j in stresses.items():
            ips[i] = (j - 0.5, ips[i][1])
        return "".join(p for _, p in sorted(ips))
    if stress is None:
        return ps
    elif stress < -1:
        return ps.replace(PRIMARY, "").replace(SECONDARY, "")
    elif stress == -1 or (stress in (0, -0.5) and PRIMARY in ps):
        return ps.replace(SECONDARY, "").replace(PRIMARY, SECONDARY)
    elif stress in (0, 0.5, 1) and all(s not in ps for s in STRESSES):
        if all(v not in ps for v in VOWELS):
            return ps
        return restress(SECONDARY + ps)
    elif stress >= 1 and PRIMARY not in ps and SECONDARY in ps:
        return ps.replace(SECONDARY, PRIMARY)
    elif stress > 1 and all(s not in ps for s in STRESSES):
        if all(v not in ps for v in VOWELS):
            return ps
        return restress(PRIMARY + ps)
    return ps


def is_digit(text):
    return bool(re.match(r"^[0-9]+$", text))


class Ctx:
    def __init__(self, future_vowel=None, future_to=False):
        self.future_vowel, self.future_to = future_vowel, future_to


class Lexicon:
    @staticmethod
    def grow_dictionary(d):
        e = {}
        for k, v in d.items():
            if len(k) < 2:
                continue
            if k == k.lower():
                if k != k.capitalize():
                    e[k.capitalize()] = v
            elif k == k.lower().capitalize():
                e[k.lower()] = v
        return {**e, **d}

    def __init__(self, british, folder):
        self.british = british
        self.cap_stresses = (0.5, 2)
        a = "gb" if british else "us"
        self.golds = self.grow_dictionary(json.load(open(os.path.join(folder, a + "_gold.json"), encoding="utf8")))
        self.silvers = self.grow_dictionary(json.load(open(os.path.join(folder, a + "_silver.json"), encoding="utf8")))

    def get_NNP(self, word):
        ps = [self.golds.get(c.upper()) for c in word if c.isalpha()]
        if None in ps:
            return None, None
        ps = apply_stress("".join(ps), 0)
        ps = ps.rsplit(SECONDARY, 1)
        return PRIMARY.join(ps), 3

    def get_special_case(self, word, tag, stress, ctx):
        if tag == "ADD" and word in ADD_SYMBOLS:
            return self.lookup(ADD_SYMBOLS[word], None, -0.5, ctx)
        elif word in SYMBOLS:
            return self.lookup(SYMBOLS[word], None, None, ctx)
        elif "." in word.strip(".") and word.replace(".", "").isalpha() and len(max(word.split("."), key=len)) < 3:
            return self.get_NNP(word)
        elif word in ("a", "A"):
            return "ɐ" if tag == "DT" else "ˈA", 4
        elif word in ("am", "Am", "AM"):
            if tag.startswith("NN"):
                return self.get_NNP(word)
            elif ctx.future_vowel is None or word != "am" or stress and stress > 0:
                return self.golds["am"], 4
            return "ɐm", 4
        elif word in ("an", "An", "AN"):
            if word == "AN" and tag.startswith("NN"):
                return self.get_NNP(word)
            return "ɐn", 4
        elif word == "I" and tag == "PRP":
            return SECONDARY + "I", 4
        elif word in ("by", "By", "BY") and self.get_parent_tag(tag) == "ADV":
            return "bˈI", 4
        elif word in ("to", "To") or (word == "TO" and tag in ("TO", "IN")):
            return {None: self.golds["to"], False: "tə", True: "tʊ"}[ctx.future_vowel], 4
        elif word in ("in", "In") or (word == "IN" and tag != "NNP"):
            stress = PRIMARY if ctx.future_vowel is None or tag != "IN" else ""
            return stress + "ɪn", 4
        elif word in ("the", "The") or (word == "THE" and tag == "DT"):
            return "ði" if ctx.future_vowel == True else "ðə", 4
        elif tag == "IN" and re.match(r"(?i)vs\.?$", word):
            return self.lookup("versus", None, None, ctx)
        elif word in ("used", "Used", "USED"):
            if tag in ("VBD", "JJ") and ctx.future_to:
                return self.golds["used"]["VBD"], 4
            return self.golds["used"]["DEFAULT"], 4
        return None, None

    @staticmethod
    def get_parent_tag(tag):
        if tag is None:
            return tag
        elif tag.startswith("VB"):
            return "VERB"
        elif tag.startswith("NN"):
            return "NOUN"
        elif tag.startswith("ADV") or tag.startswith("RB"):
            return "ADV"
        elif tag.startswith("ADJ") or tag.startswith("JJ"):
            return "ADJ"
        return tag

    def is_known(self, word, tag):
        if word in self.golds or word in SYMBOLS or word in self.silvers:
            return True
        elif not word.isalpha() or not all(ord(c) in LEXICON_ORDS for c in word):
            return False
        elif len(word) == 1:
            return True
        elif word == word.upper() and word.lower() in self.golds:
            return True
        return word[1:] == word[1:].upper()

    def lookup(self, word, tag, stress, ctx):
        is_NNP = None
        if word == word.upper() and word not in self.golds:
            word = word.lower()
            is_NNP = tag == "NNP"
        ps, rating = self.golds.get(word), 4
        if ps is None and not is_NNP:
            ps, rating = self.silvers.get(word), 3
        if isinstance(ps, dict):
            if ctx and ctx.future_vowel is None and "None" in ps:
                tag = "None"
            elif tag not in ps:
                tag = self.get_parent_tag(tag)
            ps = ps.get(tag, ps["DEFAULT"])
        if ps is None or (is_NNP and PRIMARY not in ps):
            ps, rating = self.get_NNP(word)
            if ps is not None:
                return ps, rating
        return apply_stress(ps, stress), rating

    def _s(self, stem):
        if not stem:
            return None
        elif stem[-1] in "ptkfθ":
            return stem + "s"
        elif stem[-1] in "szʃʒʧʤ":
            return stem + ("ɪ" if self.british else "ᵻ") + "z"
        return stem + "z"

    def stem_s(self, word, tag, stress, ctx):
        if len(word) < 3 or not word.endswith("s"):
            return None, None
        if not word.endswith("ss") and self.is_known(word[:-1], tag):
            stem = word[:-1]
        elif (word.endswith("'s") or (len(word) > 4 and word.endswith("es") and not word.endswith("ies"))) and self.is_known(word[:-2], tag):
            stem = word[:-2]
        elif len(word) > 4 and word.endswith("ies") and self.is_known(word[:-3] + "y", tag):
            stem = word[:-3] + "y"
        else:
            return None, None
        stem, rating = self.lookup(stem, tag, stress, ctx)
        return self._s(stem), rating

    def _ed(self, stem):
        if not stem:
            return None
        elif stem[-1] in "pkfθʃsʧ":
            return stem + "t"
        elif stem[-1] == "d":
            return stem + ("ɪ" if self.british else "ᵻ") + "d"
        elif stem[-1] != "t":
            return stem + "d"
        elif self.british or len(stem) < 2:
            return stem + "ɪd"
        elif stem[-2] in US_TAUS:
            return stem[:-1] + "ɾᵻd"
        return stem + "ᵻd"

    def stem_ed(self, word, tag, stress, ctx):
        if len(word) < 4 or not word.endswith("d"):
            return None, None
        if not word.endswith("dd") and self.is_known(word[:-1], tag):
            stem = word[:-1]
        elif len(word) > 4 and word.endswith("ed") and not word.endswith("eed") and self.is_known(word[:-2], tag):
            stem = word[:-2]
        else:
            return None, None
        stem, rating = self.lookup(stem, tag, stress, ctx)
        return self._ed(stem), rating

    def _ing(self, stem):
        if not stem:
            return None
        elif self.british:
            if stem[-1] in "əː":
                return None
        elif len(stem) > 1 and stem[-1] == "t" and stem[-2] in US_TAUS:
            return stem[:-1] + "ɾɪŋ"
        return stem + "ɪŋ"

    def stem_ing(self, word, tag, stress, ctx):
        if len(word) < 5 or not word.endswith("ing"):
            return None, None
        if len(word) > 5 and self.is_known(word[:-3], tag):
            stem = word[:-3]
        elif self.is_known(word[:-3] + "e", tag):
            stem = word[:-3] + "e"
        elif len(word) > 5 and re.search(r"([bcdgklmnprstvxz])\1ing$|cking$", word) and self.is_known(word[:-4], tag):
            stem = word[:-4]
        else:
            return None, None
        stem, rating = self.lookup(stem, tag, stress, ctx)
        return self._ing(stem), rating

    def get_word(self, word, tag, stress, ctx):
        ps, rating = self.get_special_case(word, tag, stress, ctx)
        if ps is not None:
            return ps, rating
        wl = word.lower()
        if len(word) > 1 and word.replace("'", "").isalpha() and word != word.lower() and (
            tag != "NNP" or len(word) > 7
        ) and word not in self.golds and word not in self.silvers and (
            word == word.upper() or word[1:] == word[1:].lower()
        ) and (
            wl in self.golds or wl in self.silvers or any(
                fn(wl, tag, stress, ctx)[0] for fn in (self.stem_s, self.stem_ed, self.stem_ing)
            )
        ):
            word = wl
        if self.is_known(word, tag):
            return self.lookup(word, tag, stress, ctx)
        elif word.endswith("s'") and self.is_known(word[:-2] + "'s", tag):
            return self.lookup(word[:-2] + "'s", tag, stress, ctx)
        elif word.endswith("'") and self.is_known(word[:-1], tag):
            return self.lookup(word[:-1], tag, stress, ctx)
        _s, rating = self.stem_s(word, tag, stress, ctx)
        if _s is not None:
            return _s, rating
        _ed, rating = self.stem_ed(word, tag, stress, ctx)
        if _ed is not None:
            return _ed, rating
        _ing, rating = self.stem_ing(word, tag, 0.5 if stress is None else stress, ctx)
        if _ing is not None:
            return _ing, rating
        return None, None

    @staticmethod
    def is_currency(word):
        if "." not in word:
            return True
        elif word.count(".") > 1:
            return False
        cents = word.split(".")[1]
        return len(cents) < 3 or set(cents) == {0}

    def get_number(self, word, currency, is_head, num_flags):
        suffix = re.search(r"[a-z']+$", word)
        suffix = suffix.group() if suffix else None
        word = word[:-len(suffix)] if suffix else word
        result = []
        if word.startswith("-"):
            result.append(self.lookup("minus", None, None, None))
            word = word[1:]

        def extend_num(num, first=True, escape=False):
            splits = re.split(r"[^a-z]+", num if escape else cardinal(int(num)))
            for i, w in enumerate(splits):
                if w != "and" or "&" in num_flags:
                    if first and i == 0 and len(splits) > 1 and w == "one" and "a" in num_flags:
                        result.append(("ə", 4))
                    else:
                        result.append(self.lookup(w, None, -2 if w == "point" else None, None))
                elif w == "and" and "n" in num_flags and result:
                    result[-1] = (result[-1][0] + "ən", result[-1][1])
        if is_digit(word) and suffix in ORDINALS:
            extend_num(ordinal(int(word)), escape=True)
        elif not result and len(word) == 4 and currency not in CURRENCIES and is_digit(word):
            extend_num(year(int(word)), escape=True)
        elif not is_head and "." not in word:
            num = word.replace(",", "")
            if num[0] == "0" or len(num) > 3:
                [extend_num(n, first=False) for n in num]
            elif len(num) == 3 and not num.endswith("00"):
                extend_num(num[0])
                if num[1] == "0":
                    result.append(self.lookup("O", None, -2, None))
                    extend_num(num[2], first=False)
                else:
                    extend_num(num[1:], first=False)
            else:
                extend_num(num)
        elif word.count(".") > 1 or not is_head:
            first = True
            for num in word.replace(",", "").split("."):
                if not num:
                    pass
                elif num[0] == "0" or (len(num) != 2 and any(n != "0" for n in num[1:])):
                    [extend_num(n, first=False) for n in num]
                else:
                    extend_num(num, first=first)
                first = False
        elif currency in CURRENCIES and self.is_currency(word):
            pairs = [(int(num) if num else 0, unit) for num, unit in zip(word.replace(",", "").split("."), CURRENCIES[currency])]
            if len(pairs) > 1:
                if pairs[1][0] == 0:
                    pairs = pairs[:1]
                elif pairs[0][0] == 0:
                    pairs = pairs[1:]
            for i, (num, unit) in enumerate(pairs):
                if i > 0:
                    result.append(self.lookup("and", None, None, None))
                extend_num(num, first=i == 0)
                result.append(self.stem_s(unit + "s", None, None, None) if abs(num) != 1 and unit != "pence" else self.lookup(unit, None, None, None))
        else:
            if is_digit(word):
                word = cardinal(int(word))
            elif "." not in word:
                word = (ordinal if suffix in ORDINALS else cardinal)(int(word.replace(",", "")))
            else:
                word = word.replace(",", "")
                if word[0] == ".":
                    word = "point " + " ".join(cardinal(int(n)) for n in word[1:])
                else:
                    word = floating(float(word))
            extend_num(word, escape=True)
        if not result:
            return None, None
        result, rating = " ".join(p for p, _ in result), min(r for _, r in result)
        if suffix in ("s", "'s"):
            return self._s(result), rating
        elif suffix in ("ed", "'d"):
            return self._ed(result), rating
        elif suffix == "ing":
            return self._ing(result), rating
        return result, rating

    def append_currency(self, ps, currency):
        if not currency:
            return ps
        currency = CURRENCIES.get(currency)
        currency = self.stem_s(currency[0] + "s", None, None, None)[0] if currency else None
        return f"{ps} {currency}" if currency else ps

    @staticmethod
    def numeric_if_needed(c):
        if not c.isdigit():
            return c
        n = unicodedata.numeric(c)
        return str(int(n)) if n == int(n) else c

    @staticmethod
    def is_number(word, is_head):
        if all(not is_digit(c) for c in word):
            return False
        for s in ("ing", "'d", "ed", "'s", "st", "nd", "rd", "th", "s"):
            if word.endswith(s):
                word = word[:-len(s)]
                break
        return all(is_digit(c) or c in ",." or (is_head and i == 0 and c == "-") for i, c in enumerate(word))

    def __call__(self, tk, ctx):
        word = (tk.text if tk.alias is None else tk.alias).replace("‘", "'").replace("’", "'")
        word = unicodedata.normalize("NFKC", word)
        word = "".join(self.numeric_if_needed(c) for c in word)
        stress = None if word == word.lower() else self.cap_stresses[int(word == word.upper())]
        ps, rating = self.get_word(word, tk.tag, stress, ctx)
        if ps is not None:
            return apply_stress(self.append_currency(ps, tk.currency), tk.stress), rating
        elif self.is_number(word, tk.is_head):
            ps, rating = self.get_number(word, tk.currency, tk.is_head, tk.num_flags)
            return apply_stress(ps, tk.stress), rating
        return None, None


LINK = re.compile(r"\[([^\]]+)\]\(([^\)]*)\)")


class English:
    """misaki's G2P behind spaCy, and KPipeline's splitting. `fallback`: text -> phonemes."""

    def __init__(self, british, folder):
        self.lexicon = Lexicon(british, folder)
        self.fallback = None
        self.unk = ""

    @staticmethod
    def preprocess(text):
        """-> text without its markup, [(start, end, feature)] of the marked parts."""
        result, features, last = "", [], 0
        text = text.lstrip()
        for m in LINK.finditer(text):
            result += text[last:m.start()]
            f = m.group(2)
            if is_digit(f[1 if f[:1] in ("-", "+") else 0:]):
                f = int(f)
            elif f in ("0.5", "+0.5"):
                f = 0.5
            elif f == "-0.5":
                f = -0.5
            elif len(f) > 1 and f[0] == "/" and f[-1] == "/":
                f = f[0] + f[1:].rstrip("/")
            elif len(f) > 1 and f[0] == "#" and f[-1] == "#":
                f = f[0] + f[1:].rstrip("#")
            else:
                f = None
            if f is not None:
                features.append((len(result), len(result) + len(m.group(1)), f))
            result += m.group(1)
            last = m.end()
        return result + text[last:], features

    @staticmethod
    def tokenize(tokens, features):
        # (misaki finds a part's tokens by spaCy's alignment, in which spaces in a row shift the numbers; by place here)
        out = [Tok(t[0], t[1], t[2], alias=t[4] if len(t) > 4 else None) for t in tokens]
        for a, b, v in features:
            inside = [i for i, (t, _, _, at, *_) in enumerate(tokens) if at < b and at + len(t) > a and t.strip()]
            for n, i in enumerate(inside):
                if not isinstance(v, str):
                    out[i].stress = v
                elif v.startswith("/"):
                    out[i].is_head = n == 0
                    out[i].phonemes = v.lstrip("/") if n == 0 else ""
                elif v.startswith("#"):
                    out[i].num_flags = v.lstrip("#")
        return out

    def fold_left(self, tokens):
        result = []
        for tk in tokens:
            tk = merge_tokens([result.pop(), tk], unk=self.unk) if result and not tk.is_head else tk
            result.append(tk)
        return result

    @staticmethod
    def retokenize(tokens):
        words = []
        currency = None
        for i, token in enumerate(tokens):
            if token.alias is None and token.phonemes is None:
                tks = [Tok(t, token.tag, "", num_flags=token.num_flags, stress=token.stress) for t in subtokenize(token.text)]
            else:
                tks = [token]
            if not tks:
                continue
            tks[-1].whitespace = token.whitespace
            for j, tk in enumerate(tks):
                if tk.alias is not None or tk.phonemes is not None:
                    pass
                elif tk.tag == "$" and tk.text in CURRENCIES:
                    currency = tk.text
                    tk.phonemes = ""
                elif tk.tag == ":" and tk.text in ("-", "–"):
                    tk.phonemes = "—"
                elif tk.tag in PUNCT_TAGS and not all(97 <= ord(c.lower()) <= 122 for c in tk.text):
                    tk.phonemes = PUNCT_TAG_PHONEMES.get(tk.tag, "".join(c for c in tk.text if c in PUNCTS))
                elif currency is not None:
                    if tk.tag != "CD":
                        currency = None
                    elif j + 1 == len(tks) and (i + 1 == len(tokens) or tokens[i + 1].tag != "CD"):
                        tk.currency = currency
                elif 0 < j < len(tks) - 1 and tk.text == "2" and (tks[j - 1].text[-1] + tks[j + 1].text[0]).isalpha():
                    tk.alias = "to"
                if tk.alias is not None or tk.phonemes is not None:
                    words.append(tk)
                elif words and isinstance(words[-1], list) and not words[-1][-1].whitespace:
                    tk.is_head = False
                    words[-1].append(tk)
                else:
                    words.append(tk if tk.whitespace else [tk])
        return [w[0] if isinstance(w, list) and len(w) == 1 else w for w in words]

    @staticmethod
    def token_context(ctx, ps, token):
        vowel = ctx.future_vowel
        vowel = next((None if c in NON_QUOTE_PUNCTS else (c in VOWELS) for c in ps if any(c in s for s in (VOWELS, CONSONANTS, NON_QUOTE_PUNCTS))), vowel) if ps else vowel
        future_to = token.text in ("to", "To") or (token.text == "TO" and token.tag in ("TO", "IN"))
        return Ctx(vowel, future_to)

    @staticmethod
    def resolve_tokens(tokens):
        text = "".join(tk.text + tk.whitespace for tk in tokens[:-1]) + tokens[-1].text
        prespace = " " in text or "/" in text or len({0 if c.isalpha() else (1 if is_digit(c) else 2) for c in text if c not in SUBTOKEN_JUNKS}) > 1
        for i, tk in enumerate(tokens):
            if tk.phonemes is None:
                if i == len(tokens) - 1 and tk.text in NON_QUOTE_PUNCTS:
                    tk.phonemes = tk.text
                elif all(c in SUBTOKEN_JUNKS for c in tk.text):
                    tk.phonemes = ""
            elif i > 0:
                tk.prespace = prespace
        if prespace:
            return
        indices = [(PRIMARY in tk.phonemes, stress_weight(tk.phonemes), i) for i, tk in enumerate(tokens) if tk.phonemes]
        if len(indices) == 2 and len(tokens[indices[0][2]].text) == 1:
            i = indices[1][2]
            tokens[i].phonemes = apply_stress(tokens[i].phonemes, -0.5)
            return
        elif len(indices) < 2 or sum(b for b, _, _ in indices) <= (len(indices) + 1) // 2:
            return
        indices = sorted(indices)[:len(indices) // 2]
        for _, _, i in indices:
            tokens[i].phonemes = apply_stress(tokens[i].phonemes, -0.5)

    def g2p(self, text, tokens):
        _, features = self.preprocess(text)
        tokens = self.retokenize(self.fold_left(self.tokenize(tokens, features)))
        ctx = Ctx()
        for i, w in reversed(list(enumerate(tokens))):
            if not isinstance(w, list):
                if w.phonemes is None:
                    w.phonemes, _ = self.lexicon(w, ctx)
                if w.phonemes is None and self.fallback is not None:
                    w.phonemes = self.fallback(w.text)
                ctx = self.token_context(ctx, w.phonemes, w)
                continue
            left, right = 0, len(w)
            should_fallback = False
            while left < right:
                if any(tk.alias is not None or tk.phonemes is not None for tk in w[left:right]):
                    tk = None
                else:
                    tk = merge_tokens(w[left:right])
                ps, _ = (None, None) if tk is None else self.lexicon(tk, ctx)
                if ps is not None:
                    w[left].phonemes = ps
                    for x in w[left + 1:right]:
                        x.phonemes = ""
                    ctx = self.token_context(ctx, ps, tk)
                    right = left
                    left = 0
                elif left + 1 < right:
                    left += 1
                else:
                    right -= 1
                    tk = w[right]
                    if tk.phonemes is None:
                        if all(c in SUBTOKEN_JUNKS for c in tk.text):
                            tk.phonemes = ""
                        elif self.fallback is not None:
                            should_fallback = True
                            break
                    left = 0
            if should_fallback:
                tk = merge_tokens(w)
                w[0].phonemes = self.fallback(tk.text)
                for j in range(1, len(w)):
                    w[j].phonemes = ""
            else:
                self.resolve_tokens(w)
        tokens = [merge_tokens(tk, unk=self.unk) if isinstance(tk, list) else tk for tk in tokens]
        for tk in tokens:
            if tk.phonemes:
                tk.phonemes = tk.phonemes.replace("ɾ", "T").replace("ʔ", "t")
        return tokens

    # ---- kokoro/pipeline.py

    @staticmethod
    def tokens_to_ps(tokens):
        return "".join(t.phonemes + (" " if t.whitespace else "") for t in tokens).strip()

    @staticmethod
    def tokens_to_text(tokens):
        return "".join(t.text + t.whitespace for t in tokens).strip()

    @classmethod
    def waterfall_last(cls, tokens, next_count):
        for w in ("!.?…", ":;", ",—"):
            z = next((i for i, t in reversed(list(enumerate(tokens))) if t.phonemes in set(w)), None)
            if z is None:
                continue
            z += 1
            if z < len(tokens) and tokens[z].phonemes in (")", "”"):
                z += 1
            if next_count - len(cls.tokens_to_ps(tokens[:z])) <= 510:
                return z
        return len(tokens)

    def en_tokenize(self, tokens):
        tks = []
        pcount = 0
        for t in tokens:
            t.phonemes = "" if t.phonemes is None else t.phonemes
            next_ps = t.phonemes + (" " if t.whitespace else "")
            next_pcount = pcount + len(next_ps.rstrip())
            if next_pcount > 510:
                z = self.waterfall_last(tks, next_pcount)
                yield self.tokens_to_text(tks[:z]), self.tokens_to_ps(tks[:z]), tks[:z]
                tks = tks[z:]
                pcount = len(self.tokens_to_ps(tks))
                if not tks:
                    next_ps = next_ps.lstrip()
            tks.append(t)
            pcount += len(next_ps)
        if tks:
            yield self.tokens_to_text(tks), self.tokens_to_ps(tks), tks

    def __call__(self, text, tokens):
        out = []
        for gs, ps, tks in self.en_tokenize(self.g2p(text, tokens)):
            if ps:
                out.append([gs, ps[:510], [[t.text, t.phonemes, bool(t.whitespace)] for t in tks]])
        return out


# ---------------------------------------------------------------- Chinese: pypinyin (0.56.0)

MARKS = {"ā": "a1", "á": "a2", "ǎ": "a3", "à": "a4", "ē": "e1", "é": "e2", "ě": "e3", "è": "e4", "ō": "o1", "ó": "o2", "ǒ": "o3", "ò": "o4",
         "ī": "i1", "í": "i2", "ǐ": "i3", "ì": "i4", "ū": "u1", "ú": "u2", "ǔ": "u3", "ù": "u4", "ü": "v", "ǖ": "v1", "ǘ": "v2", "ǚ": "v3", "ǜ": "v4",
         "ń": "n2", "ň": "n3", "ǹ": "n4", "ḿ": "m2", "ế": "ê2", "ề": "ê4"}
MARKS_2 = {"m̄": "m1", "m̀": "m4", "ê̄": "ê1", "ê̌": "ê3"}
INITIALS_ = "b p m f d t n l g k h j q x zh ch sh r z c s".split()
FINALS_ = set("i u ü a ia ua o uo e ie üe ai uai ei uei ao iao ou iou an ian uan üan en in uen ün ang iang uang eng ing ueng ong iong er ê".split())


def tone2(py):
    out = "".join(MARKS.get(c, c) for c in py)
    for a, b in MARKS_2.items():
        out = out.replace(a, b)
    return out


def tone3(py):
    """Style.TONE3 with neutral_tone_with_five."""
    s = re.sub(r"^([a-zêü]+)([1-5])([a-zêü]*)$", r"\1\3\2", tone2(py))
    return s if not s or re.search(r"\d", s) else s + "5"


def get_initials(py, strict=True):
    return next((i for i in INITIALS_ + ([] if strict else ["y", "w"]) if py.startswith(i)), "")


def to_normal(py):
    return re.sub(r"\d", "", tone2(py)).replace("ü", "v")


def to_finals(py):
    """Style.FINALS, strict; ü as ü."""
    py = re.sub(r"\d", "", tone2(py)).replace("v", "ü")
    raw = py
    if raw.startswith("y"):
        no = py[1:]
        py = "ü" + py[2:] if no[:1] == "u" else no if no[:1] == "i" else "i" + no
    if raw.startswith("w"):
        py = py[1:] if py[1:2] == "u" else "u" + py[1:]
    if py not in FINALS_:
        py = raw
    py = re.sub(r"^(j|q|x)u(.*)$", r"\1ü\2", py)
    py = re.sub(r"^([a-z]+)iu$", r"\1iou", py)
    py = re.sub(r"([a-z]+)ui$", r"\1uei", py)
    py = re.sub(r"([a-z]+)un$", r"\1uen", py)
    finals = py[len(get_initials(py)):]
    if finals not in FINALS_:
        finals = py[len(get_initials(py, False)):]
        return finals if finals in FINALS_ else ""
    return finals


def finals_tone3(py):
    """Style.FINALS_TONE3 with neutral_tone_with_five; ü as v."""
    py = py.replace("5", "")
    f = to_finals(py).replace("ü", "v")
    if not f:
        return f
    n = re.findall(r"\d", tone2(py))
    return f + (n[0] if n else "5")


HANS = re.compile("^[〇\ue815-\ue864\ufa18㐀-䶿一-鿿豈-\ufaff\U00020000-\U0002A6DF\U0002A703-\U0002B73F\U0002B740-\U0002B81D\U0002B825-\U0002BFD7"
                  "\U0002C025\U0002C029-\U0002CE9F\U0002D016\U0002D11B-\U0002EBD9\U0002EBF4-\U0002EE5D\U0002F80A-\U0002FA1F\U00030000-\U0003134A"
                  "\U00031350-\U00032389]+$")


class Pinyin:
    def __init__(self, single, phrases):
        self.single, self.phrases = single, phrases
        self.prefixes = {w[:i + 1] for w in phrases for i in range(len(w))}

    def segments(self, text):
        out, s, flag = [], "", None
        for c in text:
            f = bool(HANS.match(c))
            if flag is None or f == flag:
                s += c
            else:
                out.append((s, flag))
                s = c
            flag = f
        return out + [(s, flag)]

    def cut(self, text):
        """The longest phrase that begins here, else one character."""
        remain = text
        while remain:
            last = 0
            for i in range(len(remain)):
                w = remain[:i + 1]
                if w not in self.prefixes:
                    break
                if w in self.phrases:
                    last = i + 1
            yield remain[:last or 1]
            remain = remain[last or 1:]

    def raw(self, text):
        """The pinyin with its marks, for each character; what is no Chinese in one."""
        out = []
        for s, han in self.segments(text):
            if not han:
                out.append((s, False))
                continue
            for w in self.cut(s):
                if w in self.phrases:
                    out += [(x[0], True) for x in self.phrases[w]]
                else:
                    out += [(self.single[ord(c)].split(",")[0], True) if ord(c) in self.single else (c, True) for c in w]
        return out

    def lazy(self, text, style):
        return [style(p) if han else p for p, han in self.raw(text)]


# ---------------------------------------------------------------- pinyin-to-ipa, as misaki has it (transcription.py), and its tones

INITIAL_IPA = {"b": "p", "c": "ʦʰ", "ch": "\uAB67ʰ", "d": "t", "f": "f", "g": "k", "h": "x", "j": "ʨ", "k": "kʰ", "l": "l", "m": "m", "n": "n", "p": "pʰ",
               "q": "ʨʰ", "r": "ɻ", "s": "s", "sh": "ʂ", "t": "tʰ", "x": "ɕ", "z": "ʦ", "zh": "\uAB67"}
SYLLABIC_IPA = {"hm": "hm0", "hng": "hŋ0", "m": "m0", "n": "n0", "ng": "ŋ0"}
INTERJECTION_IPA = {"io": "jɔ0", "ê": "ɛ0", "er": "ɚ0", "o": "ɔ0"}
FINAL_IPA = {"a": "a0", "ai": "ai̯0", "an": "a0n", "ang": "a0ŋ", "ao": "au̯0", "e": "ɤ0", "ei": "ei̯0", "en": "ə0n", "eng": "ə0ŋ", "i": "i0", "ia": "ja0",
             "ian": "jɛ0n", "iang": "ja0ŋ", "iao": "jau̯0", "ie": "je0", "in": "i0n", "iou": "jou̯0", "ing": "i0ŋ", "iong": "jʊ0ŋ", "ong": "ʊ0ŋ", "ou": "ou̯0",
             "u": "u0", "uei": "wei̯0", "ua": "wa0", "uai": "wai̯0", "uan": "wa0n", "uen": "wə0n", "uang": "wa0ŋ", "ueng": "wə0ŋ", "uo": "wo0", "o": "wo0",
             "ü": "y0", "üe": "ɥe0", "üan": "ɥɛ0n", "ün": "y0n"}
TONES = {"1": "→", "2": "↗", "3": "↓", "4": "↘", "5": ""}


def py2ipa(py):
    """py: TONE3 with 5. The tones as misaki's retone writes them, the two vowels of zhi and zi as ɨ."""
    tone = TONES[py[-1]]
    normal = to_normal(py)
    if normal in INTERJECTION_IPA:
        return INTERJECTION_IPA[normal].replace("0", tone)
    if normal in SYLLABIC_IPA:
        return SYLLABIC_IPA[normal].replace("0", tone)
    a, b = get_initials(normal), to_finals(normal)
    if not b:
        raise ValueError(py)
    if b == "i" and a in ("zh", "ch", "sh", "r", "z", "c", "s"):
        end = "ɨ0"
    else:
        end = FINAL_IPA[b]
    return (INITIAL_IPA[a] if a else "") + end.replace("0", tone)


# ---------------------------------------------------------------- jieba (0.42.1)

MIN = -3.14e100


class Jieba:
    def __init__(self, folder):
        import pack
        self.freq, self.tags, self.total = {}, {}, 0
        for line in open(os.path.join(folder, "dict.txt"), encoding="utf8"):
            w, f, t = line.strip().split(" ")
            self.freq[w] = int(f)
            self.tags[w] = t
            self.total += int(f)
            for i in range(len(w)):
                self.freq.setdefault(w[:i + 1], 0)
        read = lambda p: pack.literal(os.path.join(folder, p))
        self.f = [read("finalseg/prob_%s.py" % x) for x in ("start", "trans", "emit")]
        self.p = [read("posseg/prob_%s.py" % x) for x in ("start", "trans", "emit")]
        self.states = read("posseg/char_state_tab.py")

    def route(self, s):
        n = len(s)
        dag = {}
        for k in range(n):
            ends, i, frag = [], k, s[k]
            while i < n and frag in self.freq:
                if self.freq[frag]:
                    ends.append(i)
                i += 1
                frag = s[k:i + 1]
            dag[k] = ends or [k]
        route = {n: (0, 0)}
        log = math.log(self.total)
        for i in range(n - 1, -1, -1):
            route[i] = max((math.log(self.freq.get(s[i:x + 1]) or 1) - log + route[x + 1][0], x) for x in dag[i])
        return route

    def chunk(self, s, one, many):
        """The best way through the words; characters left alone go to `many` together."""
        route, x, buf = self.route(s), 0, ""

        def flush():
            if len(buf) == 1:
                yield one(buf)
            elif buf and not self.freq.get(buf):
                yield from many(buf)
            else:
                for c in buf:
                    yield one(c)
        while x < len(s):
            y = route[x][1] + 1
            if y - x == 1:
                buf += s[x]
            else:
                yield from flush()
                buf = ""
                yield one(s[x:y])
            x = y
        yield from flush()

    def viterbi(self, obs):
        start, trans, emit = self.f
        v = [{y: start[y] + emit[y].get(obs[0], MIN) for y in "BMES"}]
        path = {y: [y] for y in "BMES"}
        for t in range(1, len(obs)):
            v.append({})
            new = {}
            for y in "BMES":
                e = emit[y].get(obs[t], MIN)
                p, st = max((v[t - 1][y0] + trans[y0].get(y, MIN) + e, y0) for y0 in {"B": "ES", "M": "MB", "S": "SE", "E": "BM"}[y])
                v[t][y] = p
                new[y] = path[st] + [y]
            path = new
        return path[max((v[-1][y], y) for y in "ES")[1]]

    def viterbi_tags(self, obs):
        start, trans, emit = self.p
        every = trans.keys()
        v = [{y: start[y] + emit[y].get(obs[0], MIN) for y in self.states.get(obs[0], every)}]
        back = [{y: "" for y in v[0]}]
        for t in range(1, len(obs)):
            before = [x for x in back[t - 1] if len(trans[x]) > 0]
            after = {y for x in before for y in trans[x]}
            now = set(self.states.get(obs[t], every)) & after or after or every
            v.append({})
            back.append({})
            for y in now:
                v[t][y], back[t][y] = max((v[t - 1][y0] + trans[y0].get(y, float("-inf")) + emit[y].get(obs[t], MIN), y0) for y0 in before)
        st = max((v[-1][y], y) for y in back[-1])[1]
        out = []
        for t in range(len(obs) - 1, -1, -1):
            out.append(st)
            st = back[t][st]
        return out[::-1]

    @staticmethod
    def pieces(s, marks):
        begin = nexti = 0
        for i, m in enumerate(marks):
            if m[0] == "B":
                begin = i
            elif m[0] == "E":
                yield s[begin:i + 1], m[1:]
                nexti = i + 1
            elif m[0] == "S":
                yield s[i], m[1:]
                nexti = i + 1
        if nexti < len(s):
            yield s[nexti:], marks[nexti][1:]

    def unknown(self, s):
        for blk in re.split("([\u4E00-\u9FD5]+)", s):
            if re.match("[\u4E00-\u9FD5]", blk):
                yield from (w for w, _ in self.pieces(blk, self.viterbi(blk)))
            else:
                yield from (x for x in re.split(r"([a-zA-Z0-9]+(?:\.\d+)?%?)", blk) if x)

    def lcut(self, s):
        out = []
        for blk in re.split(r"([\u4E00-\u9FD5a-zA-Z0-9+#&\._%\-]+)", s):
            if not blk:
                continue
            if re.match(r"[\u4E00-\u9FD5a-zA-Z0-9+#&\._%\-]", blk):
                out += self.chunk(blk, lambda w: w, self.unknown)
            else:
                for x in re.split(r"(\r\n|\s)", blk):
                    out += [x] if re.match(r"\r\n|\s", x) else list(x)
        return out

    def for_search(self, s):
        for w in self.lcut(s):
            for n in (2, 3):
                if len(w) > n:
                    for i in range(len(w) - n + 1):
                        if self.freq.get(w[i:i + n]):
                            yield w[i:i + n]
            yield w

    def unknown_tags(self, s):
        for blk in re.split("([\u4E00-\u9FD5]+)", s):
            if re.match("[\u4E00-\u9FD5]", blk):
                yield from ((w, t[0]) for w, t in self.pieces(blk, self.viterbi_tags(blk)))
            else:
                for x in re.split(r"([\.0-9]+|[a-zA-Z0-9]+)", blk):
                    if x:
                        yield x, "m" if re.match(r"[\.0-9]+", x) else "eng" if re.match("[a-zA-Z0-9]+", x) else "x"

    def tagged(self, s):
        out = []
        for blk in re.split(r"([\u4E00-\u9FD5a-zA-Z0-9+#&\._]+)", s):
            if re.match(r"[\u4E00-\u9FD5a-zA-Z0-9+#&\._]", blk):
                out += self.chunk(blk, lambda w: (w, self.tags.get(w, "x")), self.unknown_tags)
            else:
                for x in re.split(r"(\r\n|\s)", blk):
                    if re.match(r"\r\n|\s", x):
                        out.append((x, "x"))
                    else:
                        out += [(c, "m" if re.match(r"[\.0-9]", c) else "eng" if re.match("[a-zA-Z0-9]+", x) else "x") for c in x]
        return out


# ---------------------------------------------------------------- cn2an 0.5.24: transform(text, "an2cn")

LOW = "零一二三四五六七八九"
ORDER = ["", "十", "百", "千", "万", "十", "百", "千", "亿", "十", "百", "千", "万", "十", "百", "千"]
MEASURE = "斤|克|千克|公斤|吨|米|厘米|毫米|公里|升|毫升|元|角|分|个|只|条|张|块|瓶|杯|份|本|辆|台|匹|头|位|亩|小时|分钟|秒|天|半"


def an2cn(s, mode="low"):
    s = "".join(chr(ord(c) - 0xFEE0) if "！" <= c <= "～" else c for c in s)
    if not s or any(c not in "0123456789.-" for c in s):
        raise ValueError(s)
    sign = "负" if s[0] == "-" else ""
    s = s[1:] if sign else s
    if mode == "direct":
        return sign + "".join("点" if c == "." else LOW[int(c)] for c in s)
    parts = s.split(".")
    if len(parts) > 2:
        raise ValueError(s)
    whole = str(int(parts[0]))
    n = len(whole)
    if n > len(ORDER):
        raise ValueError(s)
    out = ""
    for i, d in enumerate(whole):
        if int(d):
            out += LOW[int(d)] + ORDER[n - i - 1]
        else:
            if not (n - i - 1) % 4:
                out += LOW[int(d)] + ORDER[n - i - 1]
            if i > 0 and not out[-1] == "零":
                out += LOW[int(d)]
    out = out.replace("零零", "零").replace("零万", "万").replace("零亿", "亿").replace("亿万", "亿").strip("零")
    out = re.sub(r"([万亿])零([一二三四五六七八九壹贰叁肆伍陆柒捌玖][千仟])", r"\1\2", out)
    if out[:2] == "一十":
        out = out[1:]
    out = sign + (out or "零")
    if len(parts) == 2:
        out += ("点" if parts[1] else "") + "".join(LOW[int(c)] for c in parts[1][:16])
    return out


def transform(text):
    def safe(f):
        def g(m):
            if not m.group():
                return ""
            try:
                return f(m.group())
            except Exception:
                return m.group()
        return g
    low = lambda m: an2cn(m.group())
    text = re.sub(rf"\d+(\.\d+)?-\d+(\.\d+)?(?=({MEASURE}))", safe(lambda s: "到".join(an2cn(x) for x in s.split("-"))), text)
    text = re.sub(r"(\d{2,4}年)?(\d{1,2}月)?(\d{1,2}日)?", safe(lambda s: re.sub(r"\d+", low, re.sub(r"\d+(?=年)", lambda m: an2cn(m.group(), "direct"), s))), text)
    text = re.sub(r"\d+/\d+", safe(lambda s: "分之".join(re.sub(r"\d+", low, s).split("/")[::-1])), text)
    text = re.sub(r"-?(\d+\.)?\d+%", safe(lambda s: "百分之" + an2cn(s[:-1])), text)
    text = re.sub(r"\d+℃", safe(lambda s: an2cn(s[:-1]) + "摄氏度"), text)
    return re.sub(r"-?(\d+\.)?\d+", safe(an2cn), text)


# ---------------------------------------------------------------- misaki/{zh,zh_frontend,tone_sandhi}.py

ZH_MAP = {"b": "ㄅ", "p": "ㄆ", "m": "ㄇ", "f": "ㄈ", "d": "ㄉ", "t": "ㄊ", "n": "ㄋ", "l": "ㄌ", "g": "ㄍ", "k": "ㄎ", "h": "ㄏ", "j": "ㄐ", "q": "ㄑ", "x": "ㄒ",
          "zh": "ㄓ", "ch": "ㄔ", "sh": "ㄕ", "r": "ㄖ", "z": "ㄗ", "c": "ㄘ", "s": "ㄙ", "a": "ㄚ", "o": "ㄛ", "e": "ㄜ", "ie": "ㄝ", "ai": "ㄞ", "ei": "ㄟ",
          "ao": "ㄠ", "ou": "ㄡ", "an": "ㄢ", "en": "ㄣ", "ang": "ㄤ", "eng": "ㄥ", "er": "ㄦ", "i": "ㄧ", "u": "ㄨ", "v": "ㄩ", "ii": "ㄭ", "iii": "十", "ve": "月",
          "ia": "压", "ian": "言", "iang": "阳", "iao": "要", "in": "阴", "ing": "应", "iong": "用", "iou": "又", "ong": "中", "ua": "穵", "uai": "外", "uan": "万",
          "uang": "王", "uei": "为", "uen": "文", "ueng": "瓮", "uo": "我", "van": "元", "vn": "云", **{p: p for p in ';:,.!?/—…"()“” 12345R'}}
OWN_PHRASES = {"开户行": [["ka1i"], ["hu4"], ["hang2"]], "发卡行": [["fa4"], ["ka3"], ["hang2"]], "放款行": [["fa4ng"], ["kua3n"], ["hang2"]],
               "茧行": [["jia3n"], ["hang2"]], "行号": [["hang2"], ["ha4o"]], "各地": [["ge4"], ["di4"]], "借还款": [["jie4"], ["hua2n"], ["kua3n"]],
               "时间为": [["shi2"], ["jia1n"], ["we2i"]], "为准": [["we2i"], ["zhu3n"]], "色差": [["se4"], ["cha1"]], "嗲": [["dia3"]], "呗": [["bei5"]],
               "不": [["bu4"]], "咗": [["zuo5"]], "嘞": [["lei5"]], "掺和": [["chan1"], ["huo5"]]}
MUST_ERHUA = set("小院儿 胡同儿 范儿 老汉儿 撒欢儿 寻老礼儿 妥妥儿 媳妇儿".split())
NOT_ERHUA = set(("虐儿 为儿 护儿 瞒儿 救儿 替儿 有儿 一儿 我儿 俺儿 妻儿 拐儿 聋儿 乞儿 患儿 幼儿 孤儿 婴儿 婴幼儿 连体儿 脑瘫儿 流浪儿 体弱儿 混血儿 蜜雪儿 "
                 "舫儿 祖儿 美儿 应采儿 可儿 侄儿 孙儿 侄孙儿 女儿 男儿 红孩儿 花儿 虫儿 马儿 鸟儿 猪儿 猫儿 狗儿 少儿").split())
NEUTRAL = set((
    "麻烦 麻利 鸳鸯 高粱 骨头 骆驼 马虎 首饰 馒头 馄饨 风筝 难为 队伍 阔气 闺女 门道 锄头 铺盖 铃铛 铁匠 钥匙 里脊 里头 "
    "部分 那么 道士 造化 迷糊 连累 这么 这个 运气 过去 软和 转悠 踏实 跳蚤 跟头 趔趄 财主 豆腐 讲究 记性 记号 认识 规矩 "
    "见识 裁缝 补丁 衣裳 衣服 衙门 街坊 行李 行当 蛤蟆 蘑菇 薄荷 葫芦 葡萄 萝卜 荸荠 苗条 苗头 苍蝇 芝麻 舒服 舒坦 舌头 "
    "自在 膏药 脾气 脑袋 脊梁 能耐 胳膊 胭脂 胡萝 胡琴 胡同 聪明 耽误 耽搁 耷拉 耳朵 老爷 老实 老婆 戏弄 将军 翻腾 罗嗦 "
    "罐头 编辑 结实 红火 累赘 糨糊 糊涂 精神 粮食 簸箕 篱笆 算计 算盘 答应 笤帚 笑语 笑话 窟窿 窝囊 窗户 稳当 稀罕 称呼 "
    "秧歌 秀气 秀才 福气 祖宗 砚台 码头 石榴 石头 石匠 知识 眼睛 眯缝 眨巴 眉毛 相声 盘算 白净 痢疾 痛快 疟疾 疙瘩 疏忽 "
    "畜生 生意 甘蔗 琵琶 琢磨 琉璃 玻璃 玫瑰 玄乎 狐狸 状元 特务 牲口 牙碜 牌楼 爽快 爱人 热闹 烧饼 烟筒 烂糊 点心 炊帚 "
    "灯笼 火候 漂亮 滑溜 溜达 温和 清楚 消息 浪头 活泼 比方 正经 欺负 模糊 槟榔 棺材 棒槌 棉花 核桃 栅栏 柴火 架势 枕头 "
    "枇杷 机灵 本事 木头 木匠 朋友 月饼 月亮 暖和 明白 时候 新鲜 故事 收拾 收成 提防 挖苦 挑剔 指甲 指头 拾掇 拳头 拨弄 "
    "招牌 招呼 抬举 护士 折腾 扫帚 打量 打算 打扮 打听 打发 扎实 扁担 戒指 懒得 意识 意思 悟性 怪物 思量 怎么 念头 念叨 "
    "别人 快活 忙活 志气 心思 得罪 张罗 弟兄 开通 应酬 庄稼 干事 帮手 帐篷 希罕 师父 师傅 巴结 巴掌 差事 工夫 岁数 屁股 "
    "尾巴 少爷 小气 小伙 将就 对头 对付 寡妇 家伙 客气 实在 官司 学问 字号 嫁妆 媳妇 媒人 婆家 娘家 委屈 姑娘 姐夫 妯娌 "
    "妥当 妖精 奴才 女婿 头发 太阳 大爷 大方 大意 大夫 多少 多么 外甥 壮实 地道 地方 在乎 困难 嘴巴 嘱咐 嘟囔 嘀咕 喜欢 "
    "喇嘛 喇叭 商量 唾沫 哑巴 哈欠 哆嗦 咳嗽 和尚 告诉 告示 含糊 吓唬 后头 名字 名堂 合同 吆喝 叫唤 口袋 厚道 厉害 千斤 "
    "包袱 包涵 匀称 勤快 动静 动弹 功夫 力气 前头 刺猬 刺激 别扭 利落 利索 利害 分析 出息 凑合 凉快 冷战 冤枉 冒失 养活 "
    "关系 先生 兄弟 便宜 使唤 佩服 作坊 体面 位置 似的 伙计 休息 什么 人家 亲戚 亲家 交情 云彩 事情 买卖 主意 丫头 丧气 "
    "两口 东西 东家 世故 不由 下水 下巴 上头 上司 丈夫 丈人 一辈 那个 菩萨 父亲 母亲 咕噜 邋遢 费用 冤家 甜头 介绍 荒唐 "
    "大人 泥鳅 幸福 熟悉 计划 扑腾 蜡烛 姥爷 照顾 喉咙 吉他 弄堂 蚂蚱 凤凰 拖沓 寒碜 糟蹋 倒腾 报复 逻辑 盘缠 喽啰 牢骚 "
    "咖喱 扫把 惦记").split())
NOT_NEUTRAL = set((
    "男子 女子 分子 原子 量子 莲子 石子 瓜子 电子 人人 虎虎 幺幺 干嘛 学子 哈哈 数数 袅袅 局地 以下 娃哈哈 花花草草 留得 "
    "耕地 想想 熙熙 攘攘 卵子 死死 冉冉 恳恳 佼佼 吵吵 打打 考考 整整 莘莘 落地 算子 家家户户 青青").split())
X = ("x", "eng")


class Chinese:
    def __init__(self, folder, v11):
        import pack
        single = {int(k): v for k, v in json.load(open(os.path.join(folder, "pypinyin/v0.56.0/pypinyin/pinyin_dict.json"), encoding="utf8")).items()}
        phrases = json.load(open(os.path.join(folder, "pypinyin/v0.56.0/pypinyin/phrases_dict.json"), encoding="utf8"))
        if v11:
            phrases.update({w: [[x] for x in p] for w, p in pack.large(folder).items()})
            phrases.update(OWN_PHRASES)
            single[ord("地")] = "de,di4"
        self.pinyin, self.jieba, self.v11 = Pinyin(single, phrases), Jieba(os.path.join(folder, "jieba/jieba")), v11
        self.english = None

    @staticmethod
    def punctuation(t):
        for a, b in (("、", ", "), ("，", ", "), ("。", ". "), ("．", ". "), ("！", "! "), ("：", ": "), ("；", "; "), ("？", "? "), ("«", " “"), ("»", "” "),
                     ("《", " “"), ("》", "” "), ("「", " “"), ("」", "” "), ("【", " “"), ("】", "” "), ("（", " ("), ("）", ") ")):
            t = t.replace(a, b)
        return t.strip()

    def __call__(self, text):
        if not text.strip():
            return ""
        text = self.punctuation(transform(text))
        if not self.v11:
            is_zh = re.match("[\u4E00-\u9FFF]", text[0])
            out = ""
            for seg in re.findall("[\u4E00-\u9FFF]+|[^\u4E00-\u9FFF]+", text):
                if is_zh:
                    seg = " ".join("".join(py2ipa(p) for p in self.pinyin.lazy(w, tone3)) for w in self.jieba.lcut(seg))
                out += seg
                is_zh = not is_zh
            return out.replace(chr(815), "")
        out = []
        for en, zh in re.findall(r"([A-Za-z '-]*[A-Za-z][A-Za-z '-]*)|([^A-Za-z]+)", text):
            en, zh = en.strip(), zh.strip()
            out.append(self.frontend(zh) if zh else self.english(en))
        return " ".join(out)

    # ---- zh_frontend.py

    def initials_finals(self, word):
        a, b = self.pinyin.lazy(word, get_initials), self.pinyin.lazy(word, finals_tone3)
        for i, c in enumerate(word):
            if c == "嗯":
                b[i] = "n2"
        for i, (c, v) in enumerate(zip(a, b)):
            if re.match(r"i\d", v):
                b[i] = v.replace("i", "ii") if c in ("z", "c", "s") else v.replace("i", "iii") if c in ("zh", "ch", "sh", "r") else v
        return a, b

    @staticmethod
    def erhua(initials, finals, word, pos):
        for i, p in enumerate(finals):
            if i == len(finals) - 1 and word[i] == "儿" and p == "er1":
                finals[i] = "er2"
        if word not in MUST_ERHUA and (word in NOT_ERHUA or pos in ("a", "j", "nr")):
            return initials, finals
        if len(finals) != len(word):
            return initials, finals
        a, b = [], []
        for i, p in enumerate(finals):
            if i == len(finals) - 1 and word[i] == "儿" and p in ("er2", "er5") and word[-2:] not in NOT_ERHUA and b:
                b[-1] = b[-1][:-1] + "R" + b[-1][-1]
            else:
                a.append(initials[i])
                b.append(p)
        return a, b

    def frontend(self, text):
        punc = frozenset(';:,.!?—…"()“”')
        toks = []
        for word, pos in self.merged(self.jieba.tagged(text)):
            if pos == "x" and "\u4E00" <= min(word) and max(word) <= "\u9FFF":
                pos = "X"
            elif pos != "x" and word in punc:
                pos = "x"
            t = [None, pos, ""]
            if pos in X:
                if not word.isspace():
                    if pos == "x" and word in punc:
                        t[0] = word
                    toks.append(t)
                elif toks:
                    toks[-1][2] += word
                continue
            elif toks and toks[-1][1] not in X and not toks[-1][2]:
                toks[-1][2] = "/"
            a, b = self.initials_finals(word)
            b = self.modified_tone(word, pos, b)
            a, b = self.erhua(a, b, word, pos)
            phones = []
            for c, v in zip(a, b):
                if c:
                    phones.append(c)
                if v and (v not in punc or v != c):
                    phones.append(v)
            phones = "_".join(phones).replace("_eR", "_er").replace("R", "_R")
            t[0] = "".join(ZH_MAP.get(p, "❓") for p in re.sub(r"(?=\d)", "_", phones).split("_"))
            toks.append(t)
        return "".join(("❓" if p is None else p) + w for p, _, w in toks)

    # ---- tone_sandhi.py

    def split_word(self, word):
        first = sorted(self.jieba.for_search(word), key=len)[0]
        if word.find(first) == 0:
            return [first, word[len(first):]]
        return [word[:-len(first)], first]

    def neural_sandhi(self, word, pos, finals):
        if word in NOT_NEUTRAL:
            return finals
        for j, item in enumerate(word):
            if j - 1 >= 0 and item == word[j - 1] and pos[0] in "nva":
                finals[j] = finals[j][:-1] + "5"
        ge = word.find("个")
        if len(word) >= 1 and word[-1] in "吧呢啊呐噻嘛吖嗨呐哦哒滴哩哟喽啰耶喔诶":
            finals[-1] = finals[-1][:-1] + "5"
        elif len(word) >= 1 and word[-1] in "的地得":
            finals[-1] = finals[-1][:-1] + "5"
        elif len(word) == 1 and word in "了着过" and pos in ("ul", "uz", "ug"):
            finals[-1] = finals[-1][:-1] + "5"
        elif len(word) > 1 and word[-1] in "们子" and pos in ("r", "n"):
            finals[-1] = finals[-1][:-1] + "5"
        elif len(word) > 1 and word[-1] in "上下" and pos in ("s", "l", "f"):
            finals[-1] = finals[-1][:-1] + "5"
        elif len(word) > 1 and word[-1] in "来去" and word[-2] in "上下进出回过起开":
            finals[-1] = finals[-1][:-1] + "5"
        elif (ge >= 1 and (word[ge - 1].isnumeric() or word[ge - 1] in "几有两半多各整每做是")) or word == "个":
            finals[ge] = finals[ge][:-1] + "5"
        elif word in NEUTRAL or word[-2:] in NEUTRAL:
            finals[-1] = finals[-1][:-1] + "5"
        words = self.split_word(word)
        parts = [finals[:len(words[0])], finals[len(words[0]):]]
        for i, w in enumerate(words):
            if w in NEUTRAL or w[-2:] in NEUTRAL:
                parts[i][-1] = parts[i][-1][:-1] + "5"
        return parts[0] + parts[1]

    @staticmethod
    def bu_sandhi(word, finals):
        if len(word) == 3 and word[1] == "不":
            finals[1] = finals[1][:-1] + "5"
        else:
            for i, c in enumerate(word):
                if c == "不" and i + 1 < len(word) and finals[i + 1][-1] == "4":
                    finals[i] = finals[i][:-1] + "2"
        return finals

    @staticmethod
    def yi_sandhi(word, finals):
        if word.find("一") != -1 and all(c.isnumeric() for c in word if c != "一"):
            return finals
        elif len(word) == 3 and word[1] == "一" and word[0] == word[-1]:
            finals[1] = finals[1][:-1] + "5"
        elif word.startswith("第一"):
            finals[1] = finals[1][:-1] + "1"
        else:
            for i, c in enumerate(word):
                if c == "一" and i + 1 < len(word):
                    if finals[i + 1][-1] in "45":
                        finals[i] = finals[i][:-1] + "2"
                    elif word[i + 1] not in "、：，；。？！“”‘’':,;.?!":
                        finals[i] = finals[i][:-1] + "4"
        return finals

    @staticmethod
    def all_three(finals):
        return all(x[-1] == "3" for x in finals)

    def three_sandhi(self, word, finals):
        two = lambda f: f[:-1] + "2"
        if len(word) == 2 and self.all_three(finals):
            finals[0] = two(finals[0])
        elif len(word) == 3:
            words = self.split_word(word)
            if self.all_three(finals):
                if len(words[0]) == 2:
                    finals[0], finals[1] = two(finals[0]), two(finals[1])
                elif len(words[0]) == 1:
                    finals[1] = two(finals[1])
            else:
                parts = [finals[:len(words[0])], finals[len(words[0]):]]
                for i, sub in enumerate(parts):
                    if self.all_three(sub) and len(sub) == 2:
                        parts[i][0] = two(parts[i][0])
                    elif i == 1 and not self.all_three(sub) and parts[i][0][-1] == "3" and parts[0][-1][-1] == "3":
                        parts[0][-1] = two(parts[0][-1])
                    finals = parts[0] + parts[1]
        elif len(word) == 4:
            parts = [finals[:2], finals[2:]]
            for sub in parts:
                if self.all_three(sub):
                    sub[0] = two(sub[0])
            finals = parts[0] + parts[1]
        return finals

    def modified_tone(self, word, pos, finals):
        return self.three_sandhi(word, self.neural_sandhi(word, pos, self.yi_sandhi(word, self.bu_sandhi(word, finals))))

    def merged(self, seg):
        # 不 + the word behind it
        new = []
        for i, (word, pos) in enumerate(seg):
            if pos not in X and i > 0 and seg[i - 1][0] == "不":
                word = "不" + word
            behind = seg[i + 1][1] if i + 1 < len(seg) else None
            if word != "不" or behind is None or behind in X:
                new.append((word, pos))
        # 听一听; 一 + the word behind it
        seg, new, skip = new, [], False
        for i, (word, pos) in enumerate(seg):
            if skip:
                skip = False
                continue
            if i >= 1 and word == "一" and i + 1 < len(seg) and seg[i - 1][0] == seg[i + 1][0] and seg[i - 1][1] == "v" and seg[i + 1][1] not in X:
                new[-1] = (new[-1][0] + "一" + seg[i + 1][0], new[-1][1])
                skip = True
            else:
                new.append((word, pos))
        seg, new = new, []
        for word, pos in seg:
            if new and new[-1][0] == "一" and pos not in X:
                new[-1] = (new[-1][0] + word, new[-1][1])
            else:
                new.append((word, pos))
        # the same word twice
        seg, new = new, []
        for word, pos in seg:
            if new and word == new[-1][0] and pos not in X:
                new[-1][0] += word
            else:
                new.append([word, pos])
        # third tones in a row: whole words, then the last and the first
        for ends in (False, True):
            seg, new = new, []
            tones = [["0"] if pos in X else self.finals(word) for word, pos in seg]
            joined = [False] * len(seg)
            for i, (word, pos) in enumerate(seg):
                if pos not in X and i >= 1 and not joined[i - 1] and (
                        tones[i - 1][-1][-1] == "3" and tones[i][0][-1] == "3" if ends else self.all_three(tones[i - 1]) and self.all_three(tones[i])):
                    before = seg[i - 1][0]
                    if not (len(before) == 2 and before[0] == before[1]) and len(before) + len(word) <= 3:
                        new[-1][0] += word
                        joined[i] = True
                    else:
                        new.append([word, pos])
                else:
                    new.append([word, pos])
        # 儿
        seg, new = new, []
        for word, pos in seg:
            if new and word == "儿" and new[-1][1] not in X:
                new[-1][0] += word
            else:
                new.append([word, pos])
        return new

    def finals(self, word):
        f = self.pinyin.lazy(word, finals_tone3)
        for i, c in enumerate(word):
            if c == "嗯":
                f[i] = "n2"
        return f


def made_up(word):
    """A fallback for the checks: any word gives something, the same in tests.rs."""
    return "ˈ" + "".join(c if c in "bdfhjklmnpstvwz" else "ə" for c in word.lower() if is_letter(c)) + "ʌt"


def sentences(line, size=400):
    """kokoro/pipeline.py: how other languages than English are cut."""
    parts = re.split(r"([.!?]+)", line)
    chunks, now = [], ""
    for i in range(0, len(parts), 2):
        s = parts[i] + (parts[i + 1] if i + 1 < len(parts) else "")
        if len(now) + len(s) <= size:
            now += s
        else:
            if now:
                chunks.append(now.strip())
            now = s
    if now:
        chunks.append(now.strip())
    return [c for c in chunks or [line[i:i + size] for i in range(0, len(line), size)] if c.strip()]


def main():
    folder = sys.argv[1]
    made = {}
    for line in sys.stdin:
        case = json.loads(line)
        k = case["lang"]
        if k not in made:
            made[k] = Chinese(folder, k == "1") if k in "z1" else English(k == "b", os.path.join(folder, "misaki"))
        g = made[k]
        out = []
        try:
            lines = [x for x in re.split(r"\n+", case["text"].strip()) if x.strip()]
            if k in "z1":
                # (the English words in between as the Rust side said them; its English is checked by itself. What is unknown is not
                # there: the network has no symbol for it. Kokoro cuts what is too long off; here it is given whole, to compare.)
                g.english = lambda w: case["english"][w]
                for text in lines:
                    for c in sentences(text):
                        ps = g(c).replace("❓", "")
                        if ps.strip():
                            out.append([c, ps, []])
            else:
                g.fallback = made_up if case["hook"] else lambda w: ""
                for text, tokens in zip(lines, case["tokens"]):
                    out += g(text, tokens)
        except Exception as e:  # (a case the official code itself falls over)
            out = {"error": f"{type(e).__name__}: {e}"}
        print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
