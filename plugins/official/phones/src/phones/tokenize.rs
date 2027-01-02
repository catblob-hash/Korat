//! spaCy's English tokenizer (explosion/spaCy, MIT: spacy/tokenizer.pyx, lang/{punctuation,char_classes,tokenizer_exceptions}.py and
//! lang/en/), whose cuts misaki builds on. Its regular expressions are written out by hand here; its lists are in data/rules.bin.

use super::chars::{digit, letter, space, RULES};
use std::collections::HashMap;
use std::sync::LazyLock;

/// A token's bytes in the text, and whether a space stands behind it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub space: bool,
}

const PUNCT: &str = "…,:;!?¿؟¡()[]{}<>_#*&。？！，、；：～·।،۔؛٪";
const QUOTES: &str = "'\"”“`‘´’‚,„»«「」『』（）〔〕【】《》〈〉〈〉⟦⟧";
const CURRENCY: &str = "$£€¥฿₽﷼₴₠₡₢₣₤₥₦₧₨₩₪₫€₭₮₯₰₱₲₳₴₵₶₷₸₹₺₻₼₽₾₿";
const DOLLARS: [&str; 3] = ["US$", "C$", "A$"];
const HYPHENS: [&str; 7] = ["-", "–", "—", "--", "---", "——", "~"];
// (one of them is two in the original, stuck together where a line ends)
const UNITS: &str = "km km² km³ m m² m³ dm dm² dm³ cm cm² cm³ mm mm² mm³ ha µm nm yd in ft kg g mg µg t lb oz m/s km/h kmh mph hPa Pa mbar mb MB kb KB gb GB tb TB T G M K % км км² км³ м м² м³ дм дм² дм³ см см² см³ мм мм² мм³ нм кг г мг м/с км/ч кПа Па мбар Кб КБ кб Мб МБ мб Гб ГБ гб Тб ТБ тбكم كم² كم³ م م² م³ سم سم² سم³ مم مم² مم³ كم غرام جرام جم كغ ملغ كوب اكواب";

fn dots(s: &str) -> usize {
    s.bytes().take_while(|&b| b == b'.').count()
}

/// How many bytes in front of a string are a token of their own.
fn prefix(s: &str) -> usize {
    let Some(c) = s.chars().next() else { return 0 };
    let more = dots(s);
    if more > 1 {
        return more;
    }
    let one = match c {
        '§' | '%' | '=' | '—' | '–' => true,
        '+' => !s[1..].starts_with(|c: char| c.is_ascii_digit()),
        _ => PUNCT.contains(c) || QUOTES.contains(c) || CURRENCY.contains(c) || RULES.icons.has(c),
    };
    if one {
        return c.len_utf8();
    }
    DOLLARS.iter().find(|d| s.starts_with(**d)).map_or(0, |d| d.len())
}

/// How many bytes at its end are.
fn suffix(s: &str) -> usize {
    static ENDS: LazyLock<Vec<&str>> = LazyLock::new(|| UNITS.split(' ').chain(DOLLARS).collect());
    let Some(c) = s.chars().next_back() else { return 0 };
    let before = |n: usize| s[..s.len() - n].chars().next_back();
    let after_digit = |n: usize| before(n).is_some_and(|b| b.is_ascii_digit());
    // (the longest one that fits is the one a search from the left finds)
    let mut n = 0;
    if c == '.' {
        let run = s.bytes().rev().take_while(|&b| b == b'.').count();
        let alone = || match before(1) {
            None => false,
            Some(b) => {
                b.is_ascii_digit()
                    || "%²-+|(?:)".contains(b)
                    || PUNCT.contains(b)
                    || QUOTES.contains(b)
                    || RULES.alpha_lower.has(b)
                    || (RULES.alpha_upper.has(b) && before(1 + b.len_utf8()).is_some_and(|a| RULES.alpha_upper.has(a)))
                    || ("FfCcKk".contains(b) && before(1 + b.len_utf8()) == Some('°'))
            }
        };
        n = if run > 1 { run } else { alone() as usize };
    } else if "—–".contains(c) || PUNCT.contains(c) || QUOTES.contains(c) || RULES.icons.has(c) {
        n = if s.ends_with("……") { "……".len() } else { c.len_utf8() };
    } else if (c == '+' || CURRENCY.contains(c)) && after_digit(c.len_utf8()) {
        n = c.len_utf8();
    } else if c == 's' || c == 'S' {
        n = before(1).filter(|q| "'’".contains(*q)).map_or(0, |q| 1 + q.len_utf8());
    }
    ENDS.iter().filter(|u| s.ends_with(**u) && after_digit(u.len())).map(|u| u.len()).fold(n, usize::max)
}

/// The bytes inside a string at which it is cut: the signs between its parts.
fn infixes(s: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut before: Option<char> = None;
    let mut at = 0;
    while let Some(c) = s[at..].chars().next() {
        let rest = &s[at..];
        let next = rest[c.len_utf8()..].chars().next();
        let alpha = |c: Option<char>| c.is_some_and(|c| RULES.alpha.has(c));
        let left = alpha(before) || before.is_some_and(|b| b.is_ascii_digit());
        let quote = |c: char| QUOTES.contains(c);
        let n = if dots(rest) > 1 {
            dots(rest)
        } else if c == '…' || RULES.icons.has(c) {
            c.len_utf8()
        } else if "+-*^".contains(c) && before.is_some_and(|b| b.is_ascii_digit()) && next.is_some_and(|n| n.is_ascii_digit() || n == '-') {
            1
        } else if c == '.' {
            (before.is_some_and(|b| RULES.alpha_lower.has(b) || quote(b)) && next.is_some_and(|n| RULES.alpha_upper.has(n) || quote(n))) as usize
        } else if c == ',' {
            (alpha(before) && alpha(next)) as usize
        } else if left && ":<>=/".contains(c) {
            alpha(next) as usize
        } else if left {
            HYPHENS.iter().find(|h| rest.starts_with(**h) && alpha(rest[h.len()..].chars().next())).map_or(0, |h| h.len())
        } else {
            0
        };
        if n > 0 {
            out.push((at, at + n));
        }
        let step = if n > 0 { n } else { c.len_utf8() };
        before = s[..at + step].chars().next_back();
        at += step;
    }
    out
}

/// Whether a string is an address of the net as a whole.
fn url(s: &str) -> bool {
    let word = |c: char| c == '_' || letter(c) || c.is_numeric();
    let mut starts = vec![0];
    if let Some(n) = s.find("://") {
        if s[..n].chars().count() > 1 && s[..n].chars().all(|c| word(c) || "+-.".contains(c)) {
            starts.push(n + 3);
        }
    }
    // (user:password@)
    let ats: Vec<usize> = s.match_indices('@').map(|m| m.0).collect();
    for i in 0..starts.len() {
        let from = starts[i];
        starts.extend(ats.iter().filter(|&&a| a > from).map(|a| a + 1));
    }
    starts.iter().any(|&p| s.get(p..).is_some_and(|h| host(h) || address(h)))
}

/// What may stand behind a host: a port, a path.
fn behind_host(mut s: &str) -> bool {
    if let Some(r) = s.strip_prefix(':') {
        let n = r.chars().take_while(|c| digit(*c).is_some()).count();
        if (2..=5).contains(&n) {
            s = &r[r.char_indices().nth(n).map_or(r.len(), |x| x.0)..];
        }
    }
    s.is_empty() || s.starts_with(['/', '?', '#'])
}

fn host(mut s: &str) -> bool {
    let inner = |c: char| c.is_ascii_alphanumeric() || ('\u{a1}'..='\u{ffff}').contains(&c);
    while let Some((label, rest)) = s.split_once('.') {
        let n = label.chars().count();
        if !(1..=64).contains(&n) || !label.starts_with(inner) || !label.ends_with(inner) || !label.chars().all(|c| inner(c) || c == '_' || c == '-') {
            return false;
        }
        let tld = rest.find(|c| !RULES.alpha_lower.has(c)).unwrap_or(rest.len());
        if (2..=63).contains(&rest[..tld].chars().count()) && behind_host(&rest[tld..]) {
            return true;
        }
        s = rest;
    }
    false
}

/// Four numbers with dots that are not of a private net.
fn address(s: &str) -> bool {
    let end = s.find(|c: char| !(c.is_ascii_digit() || c == '.')).unwrap_or(s.len());
    let parts: Vec<&str> = s[..end].split('.').collect();
    let n: Vec<u32> = parts.iter().filter(|p| (1..=3).contains(&p.len())).filter_map(|p| p.parse().ok()).collect();
    if parts.len() != 4 || n.len() != 4 || parts[0].starts_with('0') || parts[3].starts_with('0') {
        return false;
    }
    let private = n[0] == 10 || n[0] == 127 || (n[0], n[1]) == (169, 254) || (n[0], n[1]) == (192, 168) || (n[0] == 172 && (16..32).contains(&n[1]));
    !private && n[0] < 224 && n[1] < 256 && n[2] < 256 && n[3] < 255 && behind_host(&s[end..])
}

struct Special {
    /// Words that are cut by the list, as the number of bytes of each part.
    words: HashMap<&'static str, Vec<usize>>,
    /// Those that the other rules would cut as well: the parts these make, by the first one.
    broken: HashMap<String, Vec<(Vec<String>, String)>>,
}

static SPECIAL: LazyLock<Special> = LazyLock::new(|| {
    let mut s = Special { words: HashMap::new(), broken: HashMap::new() };
    for parts in &RULES.exceptions {
        let word: &'static str = Box::leak(parts.concat().into_boxed_str());
        s.words.insert(word, parts.iter().map(|p| p.len()).collect());
        if prefix(word) > 0 || suffix(word) > 0 || !infixes(word).is_empty() {
            let mut cut = Vec::new();
            chunk(word, 0, None, &mut cut);
            let cut: Vec<String> = cut.iter().map(|t| word[t.start..t.end].to_owned()).collect();
            s.broken.entry(cut[0].clone()).or_default().push((cut, word.to_owned()));
        }
    }
    s
});

/// The tokens of a stretch without spaces that begins at `at` in the text.
fn chunk(s: &str, at: usize, special: Option<&Special>, out: &mut Vec<Span>) {
    let listed = |s: &str| special.and_then(|x| x.words.get(s));
    let mut put = |start: usize, end: usize| out.push(Span { start: at + start, end: at + end, space: false });
    let parts = |start: usize, cuts: &[usize], put: &mut dyn FnMut(usize, usize)| {
        let mut p = start;
        for n in cuts {
            put(p, p + n);
            p += n;
        }
    };
    let (mut a, mut b) = (0, s.len());
    let mut ends: Vec<(usize, usize)> = Vec::new();
    let mut last = usize::MAX;
    while a < b && b - a != last && listed(&s[a..b]).is_none() {
        last = b - a;
        let now = &s[a..b];
        let pre = prefix(now);
        if pre > 0 && pre < now.len() && listed(&now[pre..]).is_some() {
            put(a, a + pre);
            a += pre;
            break;
        }
        let suf = suffix(&now[pre..]);
        if suf > 0 && suf < now.len() && listed(&now[..now.len() - suf]).is_some() {
            ends.push((b - suf, b));
            b -= suf;
            break;
        }
        // (both were looked for in what stands between, so they never overlap)
        if pre > 0 {
            put(a, a + pre);
            a += pre;
        }
        if suf > 0 {
            ends.push((b - suf, b));
            b -= suf;
        }
    }
    if a < b {
        let now = &s[a..b];
        if let Some(cuts) = listed(now) {
            parts(a, cuts, &mut put);
        } else if url(now) {
            put(a, b);
        } else {
            let mut from = a;
            for (i, j) in infixes(now) {
                if i == 0 {
                    continue;
                }
                if a + i != from {
                    put(from, a + i);
                }
                put(a + i, a + j);
                from = a + j;
            }
            if from < b {
                put(from, b);
            }
        }
    }
    for &(i, j) in ends.iter().rev() {
        put(i, j);
    }
}

/// The tokens of a text; what stands between them besides one space each is a token too.
pub fn tokenize(text: &str) -> Vec<Span> {
    let mut out: Vec<Span> = Vec::new();
    let Some(first) = text.chars().next() else { return out };
    let (mut start, mut in_space) = (0, space(first));
    let one = |a: usize, b: usize, blank: bool, out: &mut Vec<Span>| {
        if blank {
            out.push(Span { start: a, end: b, space: false });
        } else {
            chunk(&text[a..b], a, Some(&SPECIAL), out);
        }
    };
    for (i, c) in text.char_indices() {
        if space(c) != in_space {
            if start < i {
                one(start, i, in_space, &mut out);
            }
            start = i;
            if c == ' ' {
                if let Some(t) = out.last_mut() {
                    t.space = true;
                }
                start += 1;
            }
            in_space = !in_space;
        }
    }
    if start < text.len() {
        one(start, text.len(), in_space, &mut out);
    }
    mended(text, out)
}

/// Words of the list that the other rules took apart, put together again.
fn mended(text: &str, tokens: Vec<Span>) -> Vec<Span> {
    let word = |t: &Span| &text[t.start..t.end];
    let mut found: Vec<(usize, usize, &str)> = Vec::new();
    for (i, t) in tokens.iter().enumerate() {
        for (parts, whole) in SPECIAL.broken.get(word(t)).into_iter().flatten() {
            if tokens.len() - i >= parts.len() && tokens[i..].iter().zip(parts).all(|(t, p)| word(t) == p) {
                found.push((i, i + parts.len(), whole));
            }
        }
    }
    if found.is_empty() {
        return tokens;
    }
    // the longest first, then the first; each token in one of them at most
    found.sort_by_key(|&(a, b, _)| (a + tokens.len() - b, a));
    let mut taken = vec![false; tokens.len()];
    let mut at: HashMap<usize, (usize, &str)> = HashMap::new();
    for (a, b, whole) in found {
        if !taken[a] && !taken[b - 1] {
            at.insert(a, (b, whole));
        }
        taken[a..b].fill(true);
    }
    let mut out = Vec::with_capacity(tokens.len());
    let mut i = 0;
    while i < tokens.len() {
        match at.get(&i) {
            Some(&(b, whole)) => {
                let (from, space) = (tokens[i].start, tokens[b - 1].space);
                // (with a space between them they are not that word)
                if &text[from..tokens[b - 1].end] == whole {
                    let mut p = from;
                    for n in &SPECIAL.words[whole] {
                        out.push(Span { start: p, end: p + n, space: false });
                        p += n;
                    }
                    out.last_mut().expect("a word has parts").space = space;
                } else {
                    out.extend_from_slice(&tokens[i..b]);
                }
                i = b;
            }
            None => {
                out.push(tokens[i]);
                i += 1;
            }
        }
    }
    out
}
