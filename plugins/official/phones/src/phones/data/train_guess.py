"""Learns how a word is said from its letters (guess.rs): python3 -I train_guess.py SOURCES OUT [--order N] [--worth X] [--hold]
One process, Python's standard library, some minutes. SOURCES/misaki: misaki's dictionaries (Apache-2.0), the only thing learned from.

A joint n-gram model (Bisani & Ney 2008): each letter with the sounds it stands for (none, one, two) is one symbol; which sounds are
whose is found by EM; the symbols' sequences are counted, and smoothed as Kneser and Ney do. guess.rs looks for the likeliest
sequence whose letters are the word. --hold: leaves out every tenth word (by a checksum) and writes those to OUT/held_*.tsv.
"""
import json
import math
import os
import sys
import zlib
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pack

VOWELS = "AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻᵊ"
LETTERS = "abcdefghijklmnopqrstuvwxyz'"


def sounds(ps):
    """The phonemes one by one; a stress mark or a length mark belongs to its vowel."""
    out, mark = [], ""
    for c in ps:
        if c in "ˈˌ":
            mark = c
        elif c == "ː" and out:
            out[-1] += c
        else:
            out.append(mark + c)
            mark = ""
    return out if not mark else None


def words(src, a):
    """word -> its sounds: whole words, names too, no abbreviations said by their letters."""
    got = {}
    for part in ("silver", "gold"):
        for w, v in json.load(open(os.path.join(src, "misaki", f"{a}_{part}.json"), encoding="utf8")).items():
            v = v if isinstance(v, str) else v["DEFAULT"]
            if not v or len(w) < 2 or w[1:] != w[1:].lower() or not all(c in LETTERS for c in w.lower()) or (len(w) < 4 and w != w.lower()):
                continue
            s = sounds(v)
            if s and any(c in VOWELS for c in v):
                got[w.lower()] = s
    return got


def held(w):
    return zlib.crc32(w.encode()) % 10 == 0


def align(pairs, rounds=8):
    """For each word the sounds of each letter: 0, 1 or 2 of them."""
    prob = defaultdict(lambda: 1.0)
    for r in range(rounds + 1):
        last = r == rounds
        count, out, lost = defaultdict(float), [], 0
        for w, s in pairs:
            n, m = len(w), len(s)
            if m > 2 * n:
                lost += 1
                continue
            # which of the sounds a letter can reach
            fwd = [[0.0] * (m + 1) for _ in range(n + 1)]
            fwd[0][0] = 1.0
            best = [[None] * (m + 1) for _ in range(n + 1)]
            cell = []
            for i in range(n):
                row = {}
                left = n - i - 1
                for j in range(m + 1):
                    f = fwd[i][j]
                    if not f:
                        continue
                    for k in (0, 1, 2):
                        e = j + k
                        if e > m or m - e > 2 * left:
                            continue
                        p = prob[w[i], tuple(s[j:e])]
                        if k == 0:
                            p *= 0.5 if r == 0 else 1.0
                        if k == 2:
                            p *= 0.1 if r == 0 else 1.0
                        if p < 1e-12:
                            continue
                        row[j, e] = p
                        if last:
                            v = f * p
                            if v > fwd[i + 1][e]:
                                fwd[i + 1][e] = v
                                best[i + 1][e] = j
                        else:
                            fwd[i + 1][e] += f * p
                cell.append(row)
            total = fwd[n][m]
            if not total:
                lost += 1
                continue
            if last:
                e, parts = m, []
                for i in range(n, 0, -1):
                    j = best[i][e]
                    parts.append((w[i - 1], tuple(s[j:e])))
                    e = j
                out.append(parts[::-1])
                continue
            back = [0.0] * (m + 1)
            back[m] = 1.0
            for i in range(n - 1, -1, -1):
                now = [0.0] * (m + 1)
                for (j, e), p in cell[i].items():
                    b = back[e]
                    if b:
                        now[j] += p * b
                        count[w[i], tuple(s[j:e])] += fwd[i][j] * p * b / total
                back = now
        if last:
            print(f"  aligned {len(out)}, left out {lost}")
            return out
        sums = defaultdict(float)
        for (c, _), v in count.items():
            sums[c] += v
        prob = defaultdict(float, {k: v / sums[k[0]] for k, v in count.items() if v > 1e-3})
    return None


def model(rows, order, worth):
    """Kneser-Ney: for each n-gram that is kept its probability, for each that goes on the weight of the shorter ones. One is kept if
    all the words together are likelier with it by a factor of e^worth than with the shorter one instead (Stolcke 1998)."""
    seen = defaultdict(int)
    for r in rows:
        for g in r:
            seen[g] += 1
    # (a letter that got odd sounds once or twice is a wrong entry or a word like no other)
    names = sorted((g for g, n in seen.items() if n > 2), key=lambda g: (g[0], -seen[g]))
    ids = {g: i + 1 for i, g in enumerate(names)}  # (0: the beginning and the end)
    # (from the end to the beginning: English endings tell more about the rest than its beginnings)
    seqs = [[0] + [ids[g] for g in reversed(r)] + [0] for r in rows if all(g in ids for g in r)]
    print(f"  {len(ids)} symbols, {len(seqs)} words")
    B = 11
    mask = [(1 << (B * k)) - 1 for k in range(order + 1)]
    raw = [None] + [defaultdict(int) for _ in range(order)]
    counts = [None] + [defaultdict(int) for _ in range(order)]
    for s in seqs:
        key = 0
        for i, g in enumerate(s):
            key = (key << B | g) & mask[order]
            for n in range(1, min(order, i + 1) + 1):
                raw[n][key & mask[n]] += 1
            if i >= order - 1:
                counts[order][key] += 1
            elif i:
                counts[i + 1][key] += 1  # (from the beginning of the word: as often as it is there)
    # shorter ones: in how many ways they go on to the left
    for n in range(order - 1, 0, -1):
        c = counts[n]
        for key in counts[n + 1]:
            c[key & mask[n]] += 1
    probs, weight = [None] * (order + 1), [None] * (order + 1)  # (weight[n]: of contexts of n symbols)

    def chance(key, n):
        w = 1.0
        while True:
            p = probs[n].get(key)
            if p is not None:
                return w * p
            w *= weight[n - 1].get(key >> B, 1.0)
            n -= 1
            key &= mask[n]
    for n in range(1, order + 1):
        c = counts[n]
        ones, twos, threes, fours = (sum(1 for v in c.values() if v == k) for k in (1, 2, 3, 4))
        y = ones / (ones + 2 * twos)
        d = [0, max(0.1, 1 - 2 * y * twos / ones), max(0.2, 2 - 3 * y * threes / max(1, twos)), max(0.3, 3 - 4 * y * fours / max(1, threes))]
        total, given = defaultdict(int), defaultdict(float)
        for key, v in c.items():
            total[key >> B] += v
        own = {}
        for key, v in c.items():
            own[key] = (v - d[min(v, 3)]) / total[key >> B]
            given[key >> B] += own[key]
        if n == 1:
            rest = 1 - given[0]
            probs[1] = {k: own.get(k, 0) + rest / (len(ids) + 1) for k in range(len(ids) + 1)}
        else:
            weight[n - 1] = {ctx: 1 - g for ctx, g in given.items()}
            probs[n] = {k: p + weight[n - 1][k >> B] * chance(k & mask[n - 1], n - 1) for k, p in own.items()}
    before = [len(p) for p in probs[1:]]
    for n in range(order, 1, -1):
        goes_on = {k >> B for k in probs[n + 1]} if n < order else set()
        for key in [k for k in probs[n] if k not in goes_on]:
            p = probs[n][key]
            instead = weight[n - 1][key >> B] * chance(key & mask[n - 1], n - 1)
            if raw[n][key] * math.log(p / instead) < worth:
                del probs[n][key]
    for n in range(2, order + 1):
        # what is left for the shorter ones, without what they would give to those that are here
        here, there = defaultdict(float), defaultdict(float)
        for key, p in probs[n].items():
            here[key >> B] += p
            there[key >> B] += chance(key & mask[n - 1], n - 1)
        weight[n - 1] = {ctx: max(1e-6, 1 - g) / max(1e-6, 1 - there[ctx]) for ctx, g in here.items()}
    print("  n-grams:", ", ".join(f"{a} of {b}" for a, b in zip([len(p) for p in probs[1:]], before)))
    return names, [(probs[n], weight[n - 1] if n > 1 else {}) for n in range(1, order + 1)], B


def written(path, names, orders, B):
    """The model as a tree: each node an n-gram, its children those one symbol longer, in the order of their numbers."""
    # (steps of 1/12 of a natural logarithm; a weight may be above 1: from 64)
    q = lambda p: min(255, max(0, round(-math.log(p) * 12)))
    qw = lambda w: min(255, max(1, 64 + round(-math.log(w) * 12)))
    n = len(orders)
    symbols = "\n".join(c + "".join(s) if len(s) < 2 else c + s[0] + " " + s[1] for c, s in names).encode()
    level = {0: 0}
    cols = [("symbols", symbols)]
    # a child is kept only if its parent is: a pruned n-gram takes the longer ones with it
    parents = {0: None}
    allowed = {0}
    for i in range(n):
        probs, _ = orders[i]
        going = orders[i + 1][1] if i + 1 < n else {}
        by = defaultdict(list)
        for key, p in probs.items():
            if (key >> B) in allowed:
                by[key >> B].append((key & ((1 << B) - 1), p, key))
        kids, idsc, high, ps, ws, nxt = bytearray(), bytearray(), bytearray(), bytearray(), bytearray(), []
        for ctx in parents:
            row = sorted(by.get(ctx, ()))
            kids += len(row).to_bytes(2, "little")
            before = -1
            for g, p, key in row:
                step = g - before - 1
                before = g
                idsc.append(step & 255)
                high.append(step >> 8)
                ps.append(q(p))
                if i + 1 < n:
                    ws.append(qw(going[key]) if key in going else 64)
                nxt.append(key)
        parents = dict.fromkeys(nxt)
        allowed = parents
        cols += [(f"{i + 1}: children", kids[0::2] + kids[1::2]), (f"{i + 1}: symbols", idsc), (f"{i + 1}: symbols, high", high), (f"{i + 1}: chances", ps)]
        if i + 1 < n:
            cols.append((f"{i + 1}: weights", ws))
    pack.write(path, cols)


def main():
    src, out = sys.argv[1], sys.argv[2]
    order = int(sys.argv[sys.argv.index("--order") + 1]) if "--order" in sys.argv else 7
    worth = float(sys.argv[sys.argv.index("--worth") + 1]) if "--worth" in sys.argv else 2.7
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
    for a in ("us", "gb"):
        if only and a != only:
            continue
        all_words = words(src, a)
        pairs = sorted(all_words.items())
        if "--hold" in sys.argv:
            with open(os.path.join(out, f"held_{a}.tsv"), "w", encoding="utf8") as f:
                f.writelines(f"{w}\t{''.join(s)}\n" for w, s in pairs if held(w))
            pairs = [p for p in pairs if not held(p[0])]
        print(a, len(pairs), "words")
        cache = os.path.join(out, f"aligned_{a}{'_held' if '--hold' in sys.argv else ''}.json")
        if "--cache" in sys.argv and os.path.exists(cache):
            rows = [[(c, tuple(s)) for c, s in r] for r in json.load(open(cache, encoding="utf8"))]
        else:
            rows = align(pairs)
            if "--cache" in sys.argv:
                json.dump(rows, open(cache, "w", encoding="utf8"), ensure_ascii=False)
        names, orders, B = model(rows, order, worth)
        written(os.path.join(out, f"guess_{a}.bin"), names, orders, B)


if __name__ == "__main__":
    main()
