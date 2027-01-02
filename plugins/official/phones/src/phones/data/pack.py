"""Packs the tables of this folder: python3 -I pack.py SOURCES OUT. Python's standard library only; nothing of the sources is run,
their literals are read. SOURCES holds the originals in these folders (what was fetched on 2026-12-24):

    misaki/        us_gold, us_silver, gb_gold, gb_silver .json          hexgrad/misaki fba1236 (0.9.4), Apache-2.0
    spacy/         spacy/lang/{char_classes,tokenizer_exceptions}.py,    explosion/spaCy (3.8.21), MIT
                   spacy/lang/en/tokenizer_exceptions.py
    jieba/         jieba/{dict.txt,finalseg/prob_*.py,posseg/*.py}       fxsjy/jieba 67fa2e3 (0.42.1), MIT
    pypinyin/      v0.56.0/pypinyin/{phrases_dict,pinyin_dict}.json      mozillazg/python-pinyin b8b5cca (v0.56.0), MIT; made there from
                                                                         phrase-pinyin-data v0.20.1 (MIT) and pinyin-data v0.16.2 (MIT;
                                                                         Unicode's Unihan 18.0.0, zdic.net)
    pypinyin_dict/ zdic_cibs_{0..7}.py, zdic_cybs_{0..3}.py, di.py,      mozillazg/pypinyin-dict d8a12d7 (v0.9.0), MIT; phrase-pinyin-data
                   pinyin.py                                             v0.18.0 (MIT), the zdic_ ones zdic.net's data (CC0 1.0)

The package's large_pinyin_*.py, which misaki loads, must not come in here, nor its cc_cedict_*.py: the first holds the second, and that
is CC-CEDICT, CC BY-SA 4.0. `large` puts together what else is in it; zh_own.txt, our own, mends common words.

A packed file is a row of columns: for each its length, its packed length (both u32, little-endian), its bytes (zlib).
Words are sorted by their bytes and written as (letters shared with the word before, the rest).
"""
import ast
import json
import math
import os
import re
import struct
import sys
import unicodedata
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def literal(path):
    """The table a Python file holds: its first dictionary, read, not run."""
    for n in ast.parse(open(path, encoding="utf8").read()).body:
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Dict) and n.value.keys:
            return ast.literal_eval(n.value)
    raise ValueError(path)


def deflate(raw):
    best = None
    for mem in (8, 9):
        for strategy in (zlib.Z_DEFAULT_STRATEGY, zlib.Z_FILTERED):
            c = zlib.compressobj(9, zlib.DEFLATED, 15, mem, strategy)
            b = c.compress(raw) + c.flush()
            if best is None or len(b) < len(best):
                best = b
    return best


def write(path, columns):
    out = bytearray()
    for name, raw in columns:
        packed = deflate(bytes(raw))
        out += len(raw).to_bytes(4, "little") + len(packed).to_bytes(4, "little") + packed
        print(f"  {name}: {len(raw)} -> {len(packed)}")
    open(path, "wb").write(out)
    print(f"{os.path.basename(path)}: {len(out)}")


def front(strings, end):
    """Byte strings as two columns: letters shared with the one before (at most 255), the rest + an end byte."""
    shared, rest, before = bytearray(), bytearray(), b""
    for s in strings:
        n = 0
        while n < min(len(before), len(s), 255) and before[n] == s[n]:
            n += 1
        assert end not in s
        shared.append(n)
        rest += s[n:] + bytes([end])
        before = s
    return shared, rest


# ---------------------------------------------------------------- English

# the phonemes as single bytes (1 ..), the readings' tags behind them
PHONES = "AIOQWYabdfhijklmnpstuvwzæðŋɑɒɔəɛɜɡɪɹɾʃʊʌʒʤʧˈˌːθᵊᵻʔ"
TAGS = ["DEFAULT", "NOUN", "VERB", "ADJ", "ADV", "None", "VBD", "VBN", "VBP", "DT"]


def reading(v):
    """phonemes; or for each tag its byte (128 + its number) and its phonemes (0x7f: none, the letters are said)"""
    code = lambda p: bytes(PHONES.index(c) + 1 for c in p)
    if isinstance(v, str):
        return code(v)
    return b"".join(bytes([128 + TAGS.index(t)]) + (b"\x7f" if p is None else code(p)) for t, p in v.items())


def english(src, out):
    for a in ("us", "gb"):
        gold = json.load(open(os.path.join(src, "misaki", a + "_gold.json"), encoding="utf8"))
        silver = json.load(open(os.path.join(src, "misaki", a + "_silver.json"), encoding="utf8"))
        # (a word in both: the silver one is never looked at, but for a name in capitals, where only gold counts anyway)
        words = sorted(set(gold) | set(silver), key=lambda w: w.encode())
        shared, rest = front([w.encode() for w in words], 10)
        # which are gold: a run length for each change
        runs, now, n = bytearray(), True, 0
        for w in words:
            if (w in gold) == now:
                n += 1
            else:
                runs += n.to_bytes(3, "little")
                now, n = not now, 1
        runs += n.to_bytes(3, "little")
        ps, pr = front([reading(gold[w] if w in gold else silver[w]) for w in words], 0)
        write(os.path.join(out, a + ".bin"), [("shared letters", shared), ("letters", rest), ("gold", runs), ("shared phonemes", ps), ("phonemes", pr)])


# ---------------------------------------------------------------- spaCy's tokenizer rules


def constants(path):
    """The module-level strings of char_classes.py, by reading its assignments."""
    calls = {"split_chars": lambda s: s.strip().split(" "), "merge_chars": lambda s: s.strip().replace(" ", "|"), "group_chars": lambda s: s.strip().replace(" ", "")}
    names = {}

    def value(n):
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Name):
            return names[n.id]
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
            return value(n.left) + value(n.right)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in calls:
            return calls[n.func.id](value(n.args[0]))
        raise ValueError(ast.dump(n))

    for n in ast.parse(open(path, encoding="utf8").read()).body:
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name):
            try:
                names[n.targets[0].id] = value(n.value)
            except (ValueError, KeyError):
                pass
    return names


def ranges(cls):
    """A regular expression's class as sorted, joined ranges of code points."""
    cs = [int(m.group(1) or m.group(2), 16) if m.group(1) or m.group(2) else ("-" if m.group(0) == "-" else ord(m.group(0)[-1]))
          for m in re.finditer(r"\\u([0-9A-Fa-f]{4})|\\U([0-9A-Fa-f]{8})|\\.|.", cls)]
    got, i = [], 0
    while i < len(cs):
        if i + 2 < len(cs) and cs[i + 1] == "-":
            got.append((cs[i], cs[i + 2]))
            i += 3
        else:
            got.append((cs[i], cs[i]))
            i += 1
    out = []
    for a, b in sorted(got):
        if out and a <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def exceptions(src):
    """The words spaCy cuts by a list: word -> its parts. (en/tokenizer_exceptions.py's loops, written out.)"""
    e = {}

    def both(w):
        return [w, w.title()]

    def add(*parts):
        e["".join(parts)] = list(parts)
    for w in both("i"):
        add(w, "'m"), add(w, "m"), add(w, "'m", "a"), add(w, "m", "a")
    for p in "i you he she it we they".split():
        for w in both(p):
            add(w, "'ll"), add(w, "ll"), add(w, "'ll", "'ve"), add(w, "ll", "ve"), add(w, "'d"), add(w, "d"), add(w, "'d", "'ve"), add(w, "d", "ve")
    for p in "i you we they".split():
        for w in both(p):
            add(w, "'ve"), add(w, "ve")
    for p in "you we they".split():
        for w in both(p):
            add(w, "'re"), add(w, "re")
    for p in "he she it".split():
        for w in both(p):
            add(w, "'s"), add(w, "s")
    for p in "who what when where why how there that this these those".split():
        for w in both(p):
            if p not in ("these", "those"):
                add(w, "'s"), add(w, "s")
            add(w, "'ll"), add(w, "ll"), add(w, "'ll", "'ve"), add(w, "ll", "ve")
            if p not in ("that", "this"):
                add(w, "'re"), add(w, "re"), add(w, "'ve"), add(w, "ve")
            add(w, "'d"), add(w, "d"), add(w, "'d", "'ve"), add(w, "d", "ve")
    for v in "ca could do does did had may might must need ought sha should wo would".split():
        for w in both(v):
            add(w, "n't"), add(w, "nt"), add(w, "n't", "'ve"), add(w, "nt", "ve")
    for v in "could might must should would".split():
        for w in both(v):
            add(w, "'ve"), add(w, "ve")
    for v in "ai are is was were have has dare".split():
        for w in both(v):
            add(w, "n't"), add(w, "nt")
    for v in "doin goin nothin nuthin ol somethin".split():
        for w in both(v):
            add(w), add(w + "'")
    for w in "em ll nuff".split():
        add(w), add("'" + w)
    for h in range(1, 13):
        for p in ("a.m.", "am", "p.m.", "pm"):
            add(str(h), p)
    for parts in ("y' all|y all|how 'd 'y|How 'd 'y|not 've|not ve|Not 've|Not ve|can not|Can not|gon na|Gon na|got ta|Got ta|let 's|Let 's|c'm on|C'm on").split("|"):
        add(*parts.split())
    # the rest are single words and signs, taken from the lists in the two files
    base = open(os.path.join(src, "spacy/spacy/lang/tokenizer_exceptions.py"), encoding="utf8").read()
    own = open(os.path.join(src, "spacy/spacy/lang/en/tokenizer_exceptions.py"), encoding="utf8").read()
    tail = own[own.index("_exc.update(_other_exc)"):]
    for m in re.finditer(r"\{ORTH: (\"[^\"]*\")", tail):
        add(ast.literal_eval(m.group(1)))
    lists = [n for n in ast.walk(ast.parse(tail)) if isinstance(n, ast.List) and n.elts and all(isinstance(x, ast.Constant) for x in n.elts)]
    for n in lists:
        for x in n.elts:
            add(x.value)
    for n in ast.walk(ast.parse(base)):
        if isinstance(n, ast.List) and n.elts and all(isinstance(x, ast.Constant) for x in n.elts):
            for x in n.elts:
                add(x.value)
    for m in re.finditer(r"^    \{ORTH: (\"[^\"]*\")", base, re.M):
        add(ast.literal_eval(m.group(1)))
    smileys = re.search(r'emoticons = set\(\s*r"""(.*?)"""', base, re.S).group(1).split()
    for s in smileys:
        # (not "8)": spaCy's list makes a face of the number and the bracket in "(section 8)")
        if s not in ("8)", "8-)"):
            add(s)
    for u in "cfkCFK":
        add("°", u, ".")
    for w in ("Ill ill Its its Hell hell Shell shell Shed shed were Were Well well Whore whore").split():
        e.pop(w, None)
    return {k: v for k, v in e.items() if not k.isspace()}


def rules(src, out):
    c = constants(os.path.join(src, "spacy/spacy/lang/char_classes.py"))
    e = exceptions(src)
    print("  exceptions:", len(e))
    words = "\n".join("\t".join(v) for _, v in sorted(e.items())).encode()
    cols = [("exceptions", words)]
    for name in ("ALPHA", "ALPHA_LOWER", "ALPHA_UPPER", "ICONS"):
        cols.append((name, b"".join(x.to_bytes(4, "little") for r in ranges(c[name]) for x in r)))
    zeros = [i for i in range(0x110000) if unicodedata.category(chr(i)) == "Nd" and unicodedata.decimal(chr(i)) == 0]
    cols.append(("zeros of the digits", b"".join(x.to_bytes(4, "little") for x in zeros)))
    write(os.path.join(out, "rules.bin"), cols)


# ---------------------------------------------------------------- Chinese


def var(x):
    """A number below 16830 in one or two bytes."""
    return bytes([x]) if x < 190 else bytes([190 + (x - 190 >> 8), (x - 190) & 255])


def two(name, numbers):
    """Numbers below 65536 as two columns, the low and the high bytes."""
    return [(name, bytes(x & 255 for x in numbers)), (name + ", high", bytes(x >> 8 for x in numbers))]


def counts_of(probs):
    """jieba's chances are logarithms of count / sum: these two numbers again."""
    least = min(probs.values())
    for k in range(1, 100000):
        n = round(k / math.exp(least))
        got = {c: round(math.exp(v) * n) for c, v in probs.items()}
        if all(x > 0 and abs(math.log(x / n) - probs[c]) < 1e-14 * max(1, abs(probs[c])) for c, x in got.items()):
            return n, got
    raise ValueError(len(probs))


def leb(x):
    out = bytearray()
    while x > 127:
        out.append(x & 127 | 128)
        x >>= 7
    out.append(x)
    return bytes(out)


first = lambda d: {w: [x[0] for x in v] for w, v in d.items()}


def own_phrases():
    """zh_own.txt: word -> its syllables."""
    d = {}
    for line in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "zh_own.txt"), encoding="utf8"):
        if not line.startswith("#"):
            w, p = line.rstrip("\n").split(": ")
            assert w not in d and len(p.split(" ")) == len(w), w
            d[w] = p.split(" ")
    return d


def large(src):
    """The phrases the voices of 1.1 have beside pypinyin's own, in the order of phrase-pinyin-data's large_pinyin.txt (the later one
    counts), without its cc_cedict.txt."""
    d = {}
    for name in [f"zdic_cibs_{i}" for i in range(8)] + [f"zdic_cybs_{i}" for i in range(4)] + ["di", "pinyin"]:
        d.update(first(literal(os.path.join(src, "pypinyin_dict", name + ".py"))))
    d.update(own_phrases())
    return d


def chinese(src, out):
    import misaki_ref as ref
    jieba = {}
    for line in open(os.path.join(src, "jieba/jieba/dict.txt"), encoding="utf8"):
        w, f, t = line.rstrip("\n").split(" ")
        jieba[w] = (int(f), t)
    single = {int(k): v.split(",")[0] for k, v in json.load(open(os.path.join(src, "pypinyin/v0.56.0/pypinyin/pinyin_dict.json"), encoding="utf8")).items()}
    base = first(json.load(open(os.path.join(src, "pypinyin/v0.56.0/pypinyin/phrases_dict.json"), encoding="utf8")))
    more = {**base, **large(src), **first(ref.OWN_PHRASES)}
    # Every phrase stays: one that reads as its characters do still keeps the next one from beginning inside it. Only its reading goes.
    words = sorted(set(jieba) | set(more))
    letters = sorted({c for w in words for c in w})
    place = {c: i for i, c in enumerate(letters)}
    often = {}
    for w in words:
        for c in w:
            often[c] = often.get(c, 0) + 1
    ranked = sorted(letters, key=lambda c: (-often[c], c))
    rank = {c: i for i, c in enumerate(ranked)}
    shared, length, step, rest = bytearray(), bytearray(), bytearray(), bytearray()
    before = ""
    for w in words:
        n = 0
        while n < min(len(before), len(w)) and before[n] == w[n]:
            n += 1
        shared.append(n)
        length.append(len(w))
        # (sorted: the first letter that differs is a later one)
        step += var(place[w[n]] - (place[before[n]] + 1 if n < len(before) else 0))
        for c in w[n + 1:]:
            rest += var(rank[c])
        before = w
    cols = [("letters", "".join(letters).encode())] + two("letters by use", [place[c] for c in ranked])
    cols += [("shared", shared), ("length", length), ("next letter", step), ("the rest", rest)]
    # 1: jieba's, 2: pypinyin's, 4: for 1.1 as well
    cols.append(("kinds", bytes((w in jieba) | (w in base) << 1 | (w in more) << 2 for w in words)))
    own = [w for w in words if w in jieba]
    uses = {}
    for w in own:
        uses[jieba[w][0]] = uses.get(jieba[w][0], 0) + 1
    values = sorted(uses, key=lambda f: (-uses[f], f))
    number = {f: i for i, f in enumerate(values)}
    tags = sorted({t for _, t in jieba.values()})
    cols += [("numbers", b"".join(leb(f) for f in values)), ("number of each", b"".join(var(number[jieba[w][0]]) for w in own)),
             ("tags", "\n".join(tags).encode()), ("tag of each", bytes(tags.index(jieba[w][1]) for w in own))]
    # syllables: initial and final (v1.1), phonemes (v1.0)
    known = sorted(set(single.values()) | {x for d in (base, more) for v in d.values() for x in v} | {"de"})
    rows = []
    for p in known:
        try:
            ipa = ref.py2ipa(ref.tone3(p)).replace("\u032f", "")
        except (ValueError, KeyError):
            ipa = ""
            print("  no phonemes for", p)
        rows.append("\t".join((ref.get_initials(p), ref.finals_tone3(p), ipa)))
    syllable = {p: i for i, p in enumerate(known)}
    cols.append(("syllables", "\n".join(rows).encode()))
    chars = sorted(single)
    cols += [("characters", b"".join(leb(b - a) for a, b in zip([0] + chars, chars)))] + two("reading of each", [syllable[single[c]] for c in chars])
    # phrases that are not read as their characters; those pypinyin alone reads otherwise than with the others
    plain = lambda w, s: [s.get(ord(c)) for c in w]
    with_de = {**single, ord("地"): "de"}
    for name, d, unlike in (("phrases", more, lambda w: more[w] != plain(w, with_de)),
                            ("phrases of v1.0", base, lambda w: base[w] != (more[w] if more[w] != plain(w, with_de) else plain(w, single)))):
        at, readings, last = bytearray(), [], 0
        for i, w in enumerate(words):
            if w in d and unlike(w):
                at += leb(i - last)
                last = i
                readings += [syllable[p] for p in d[w]]
        cols += [(name, at)] + two(name + ", readings", readings)
    # the two hidden Markov models: chances of the first state, from state to state, of characters by state
    for name in ("finalseg", "posseg"):
        start, trans, emit = (literal(os.path.join(src, f"jieba/jieba/{name}/prob_{x}.py")) for x in ("start", "trans", "emit"))
        states = sorted(start)
        cols.append((name + " states", "\n".join("".join(s) for s in states).encode()))
        cols.append((name + " start", b"".join(struct.pack("<d", start[s]) for s in states)))
        cols.append((name + " steps", b"".join(leb(len(trans[s])) + b"".join(bytes([states.index(t)]) for t in sorted(trans[s])) for s in states)))
        cols.append((name + " chances of steps", b"".join(struct.pack("<d", trans[s][t]) for s in states for t in sorted(trans[s]))))
        listed = literal(os.path.join(src, "jieba/jieba/posseg/char_state_tab.py")) if name == "posseg" else {}
        listed = {c: set(v) for c, v in listed.items()}
        sums, at, number = bytearray(), bytearray(), bytearray()
        for s in states:
            if not emit[s]:
                sums += leb(0) + leb(0)
                continue
            n, got = counts_of(emit[s])
            got.update({c: 0 for c, v in listed.items() if s in v and c not in got})  # (0: listed, but without a chance)
            sums += leb(n) + leb(len(got))
            last = 0
            for c in sorted(got):
                # (whether the character's own list has the state goes with the number)
                at += leb(ord(c) - last)
                last = ord(c)
                number += leb(got[c] * 2 + (s in listed.get(c, ())))
        cols += [(name + " sums", sums), (name + " characters", at), (name + " counts", number)]
    write(os.path.join(out, "zh.bin"), cols)


if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    todo = sys.argv[3:] or ["english", "rules", "chinese"]
    for t in todo:
        globals()[t](src, out)
