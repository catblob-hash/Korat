//! jieba 0.42.1 (fxsjy/jieba, MIT): cuts Chinese into words, and tells their parts of speech. The likeliest way through the words of
//! its dictionary; what that leaves as single characters is put together by a hidden Markov model.

use super::table::{unpack, Strings};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::LazyLock;

/// jieba's least chance.
const MIN: f64 = -3.14e100;

/// Reads the numbers of data/pack.py: seven bits a byte.
struct Leb<'a>(&'a [u8]);

impl Iterator for Leb<'_> {
    type Item = u32;
    fn next(&mut self) -> Option<u32> {
        let (mut x, mut at) = (0, 0);
        loop {
            let (&b, rest) = self.0.split_first()?;
            self.0 = rest;
            x |= u32::from(b & 127) << at;
            if b < 128 {
                return Some(x);
            }
            at += 7;
        }
    }
}

/// Numbers in one byte or two.
struct Var<'a>(&'a [u8]);

impl Iterator for Var<'_> {
    type Item = usize;
    fn next(&mut self) -> Option<usize> {
        let (&a, rest) = self.0.split_first()?;
        if a < 190 {
            self.0 = rest;
            return Some(a as usize);
        }
        let (&b, rest) = rest.split_first()?;
        self.0 = rest;
        Some(190 + ((a as usize - 190) << 8 | b as usize))
    }
}

fn wide(low: &[u8], high: &[u8]) -> Vec<u16> {
    low.iter().zip(high).map(|(l, h)| u16::from(*l) | u16::from(*h) << 8).collect()
}

fn doubles(b: &[u8]) -> Vec<f64> {
    b.as_chunks().0.iter().map(|b| f64::from_le_bytes(*b)).collect()
}

/// A syllable: its beginning and its end with the tone (pypinyin's INITIALS and FINALS_TONE3), and the phonemes of Kokoro 1.0.
pub struct Syllable {
    pub initial: String,
    pub end: String,
    pub ipa: String,
}

/// A hidden Markov model: how likely it begins with a state, one follows another, a state has a character.
struct Model {
    states: Vec<String>,
    start: Vec<f64>,
    steps: Vec<Vec<(u8, f64)>>,
    /// For each character its states: (state, chance, whether jieba lists it with that character).
    of: HashMap<char, Vec<(u8, f64, bool)>>,
}

/// All Chinese tables.
pub struct Tables {
    pub words: Strings,
    /// 1: a word of jieba's, 2: a phrase of pypinyin's, 4: one the voices of 1.1 have (data/pack.py, `large`).
    pub kinds: Vec<u8>,
    freq: Vec<u32>,
    tags: Vec<String>,
    tag: Vec<u8>,
    total: f64,
    pub syllables: Vec<Syllable>,
    characters: Vec<u32>,
    readings: Vec<u16>,
    phrases: [HashMap<u32, Vec<u16>>; 2],
    cut: Model,
    tagging: Model,
}

pub static TABLES: LazyLock<Tables> = LazyLock::new(|| Tables::load(include_bytes!("data/zh.bin")));

impl Model {
    fn load(next: &mut dyn FnMut() -> Vec<u8>) -> Model {
        let states: Vec<String> = String::from_utf8(next()).expect("text").lines().map(str::to_owned).collect();
        let start = doubles(&next());
        let to = next();
        let chances = doubles(&next());
        let (mut to, mut chances) = (to.iter(), chances.into_iter());
        let steps = states.iter().map(|_| { let n = *to.next().expect("a number"); (0..n).map(|_| (*to.next().expect("a state"), chances.next().expect("a chance"))).collect() }).collect();
        let (sums, at, counts) = (next(), next(), next());
        let (mut sums, mut at, mut counts) = (Leb(&sums), Leb(&at), Leb(&counts));
        let mut of: HashMap<char, Vec<(u8, f64, bool)>> = HashMap::new();
        for s in 0..states.len() {
            let (sum, n) = (sums.next().expect("a sum"), sums.next().expect("a number"));
            let mut c = 0;
            for _ in 0..n {
                c += at.next().expect("a character");
                let k = counts.next().expect("a count");
                let chance = if k > 1 { (f64::from(k / 2) / f64::from(sum)).ln() } else { MIN };
                of.entry(char::from_u32(c).expect("a character")).or_default().push((s as u8, chance, k % 2 == 1));
            }
        }
        Model { states, start, steps, of }
    }

    fn chance(&self, c: char, state: u8) -> f64 {
        self.of.get(&c).and_then(|v| v.iter().find(|x| x.0 == state)).map_or(MIN, |x| x.1)
    }

    /// The likeliest states of characters. `next`: (the ways so far, the character) -> the states it may have.
    fn best(&self, text: &[char], first: &[u8], next: impl Fn(&[u8], char) -> Vec<u8>, last: impl Fn(u8) -> bool) -> Vec<u8> {
        // (state, chance, the way it came)
        let mut ways: Vec<Vec<(u8, f64, u8)>> = vec![first.iter().map(|&s| (s, self.start[s as usize] + self.chance(text[0], s), 0)).collect()];
        for &c in &text[1..] {
            let before: Vec<(u8, f64)> = ways[ways.len() - 1].iter().map(|w| (w.0, w.1)).filter(|w| !self.steps[w.0 as usize].is_empty()).collect();
            let states: Vec<u8> = before.iter().map(|w| w.0).collect();
            let now = next(&states, c)
                .into_iter()
                .map(|s| {
                    let here = self.chance(c, s);
                    // (of two that are alike jieba takes the later state)
                    let mut best = (f64::NEG_INFINITY, 0);
                    for &(b, p) in &before {
                        let step = self.steps[b as usize].iter().find(|x| x.0 == s).map_or(f64::NEG_INFINITY, |x| x.1);
                        let p = p + step + here;
                        if p > best.0 || (p == best.0 && b >= best.1) {
                            best = (p, b);
                        }
                    }
                    (s, best.0, best.1)
                })
                .collect();
            ways.push(now);
        }
        let mut best: Option<(f64, u8)> = None;
        for &(s, p, _) in ways[ways.len() - 1].iter().filter(|w| last(w.0)) {
            if best.is_none_or(|b| p > b.0 || (p == b.0 && s > b.1)) {
                best = Some((p, s));
            }
        }
        let mut s = best.map_or(0, |b| b.1);
        let mut out = vec![0; text.len()];
        for t in (0..text.len()).rev() {
            out[t] = s;
            s = ways[t].iter().find(|w| w.0 == s).map_or(0, |w| w.2);
        }
        out
    }
}

/// Where words begin and end by their characters' states: (from, to, the character whose state names the word).
fn spans(states: impl Iterator<Item = u8>) -> Vec<(usize, usize, usize)> {
    let mut out = Vec::new();
    let (mut begin, mut next, mut n) = (0, 0, 0);
    for (i, s) in states.enumerate() {
        match s {
            b'B' => begin = i,
            b'E' => {
                out.push((begin, i + 1, i));
                next = i + 1;
            }
            b'S' => {
                out.push((i, i + 1, i));
                next = i + 1;
            }
            _ => {}
        }
        n = i + 1;
    }
    if next < n {
        out.push((next, n, next));
    }
    out
}

fn han(c: char) -> bool {
    ('\u{4e00}'..='\u{9fd5}').contains(&c)
}

fn text(c: &[char]) -> String {
    c.iter().collect()
}

/// A text in stretches for which `is` gives the same.
fn runs(c: &[char], is: impl Fn(char) -> bool) -> Vec<(&[char], bool)> {
    c.chunk_by(|a, b| is(*a) == is(*b)).map(|r| (r, is(r[0]))).collect()
}

impl Tables {
    fn load(file: &[u8]) -> Tables {
        let mut cols = unpack(file).into_iter();
        let mut next = move || cols.next().expect("a column");
        let letters: Vec<char> = String::from_utf8(next()).expect("text").chars().collect();
        let ranked = { let low = next(); wide(&low, &next()) };
        let (shared, length, step, rest) = (next(), next(), next(), next());
        let (mut step, mut rest) = (Var(&step), Var(&rest));
        let mut words = Strings::default();
        let mut now: Vec<usize> = Vec::new();
        let mut bytes = String::new();
        for (&n, &len) in shared.iter().zip(&length) {
            let n = n as usize;
            let from = now.get(n).map_or(0, |x| x + 1);
            now.truncate(n);
            now.push(from + step.next().expect("a letter"));
            while now.len() < len as usize {
                now.push(ranked[rest.next().expect("a letter")] as usize);
            }
            bytes.clear();
            bytes.extend(now.iter().map(|&i| letters[i]));
            words.push(bytes.as_bytes());
        }
        let kinds = next();
        let values: Vec<u32> = Leb(&next()).collect();
        let of_each = next();
        let mut of_each = Var(&of_each);
        let freq: Vec<u32> = kinds.iter().map(|k| if k & 1 > 0 { values[of_each.next().expect("a number")] } else { 0 }).collect();
        let tags = String::from_utf8(next()).expect("text").lines().map(str::to_owned).collect();
        let mut of_each = next().into_iter();
        let tag = kinds.iter().map(|k| if k & 1 > 0 { of_each.next().expect("a tag") } else { u8::MAX }).collect();
        let syllables = String::from_utf8(next())
            .expect("text")
            .lines()
            .map(|l| {
                let mut p = l.split('\t').map(str::to_owned);
                let mut part = || p.next().unwrap_or_default();
                Syllable { initial: part(), end: part(), ipa: part() }
            })
            .collect();
        let mut last = 0;
        let characters = Leb(&next()).map(|d| { last += d; last }).collect();
        let readings = { let low = next(); wide(&low, &next()) };
        let mut phrases = || {
            let at = next();
            let read = { let low = next(); wide(&low, &next()) };
            let (mut i, mut from) = (0, 0);
            let mut out = HashMap::new();
            for d in Leb(&at) {
                i += d;
                let n = std::str::from_utf8(words.get(i as usize)).expect("text").chars().count();
                out.insert(i, read[from..from + n].to_vec());
                from += n;
            }
            out
        };
        let phrases = [phrases(), phrases()];
        let (cut, tagging) = (Model::load(&mut next), Model::load(&mut next));
        let total = freq.iter().map(|&f| f64::from(f)).sum::<f64>();
        Tables { words, kinds, freq, tags, tag, total, syllables, characters, readings, phrases, cut, tagging }
    }

    /// The words of `kind` that begin at the start of a text: (how many characters, which).
    fn prefixes<'a>(&'a self, text: &'a [char], kind: u8) -> impl Iterator<Item = (usize, usize)> + 'a {
        let mut within: Range<usize> = 0..self.words.len();
        let mut head = String::new();
        text.iter().enumerate().map_while(move |(i, c)| {
            head.push(*c);
            within = self.words.beginning(within.clone(), head.as_bytes());
            // (the word itself is the first of those that begin with it)
            (!within.is_empty()).then(|| (i + 1, within.start, self.words.get(within.start) == head.as_bytes() && self.kinds[within.start] & kind > 0))
        }).filter(|x| x.2).map(|x| (x.0, x.1))
    }

    fn freq(&self, word: &str) -> u32 {
        self.words.find(word.as_bytes()).map_or(0, |i| self.freq[i])
    }

    fn tag(&self, word: &str) -> &str {
        self.words.find(word.as_bytes()).and_then(|i| self.tags.get(self.tag[i] as usize)).map_or("x", String::as_str)
    }

    /// The likeliest way through the words of a stretch; characters left alone go to `many` together.
    fn walk<T>(&self, s: &[char], one: impl Fn(&[char]) -> T, many: impl Fn(&[char], &mut Vec<T>), out: &mut Vec<T>) {
        let n = s.len();
        let all = self.total.ln();
        let mut route = vec![(0.0f64, 0usize); n + 1];
        for i in (0..n).rev() {
            let way = |f: u32, end: usize| (f64::from(f.max(1)).ln() - all + route[end].0, end);
            // (of two that are alike jieba takes the longer word)
            let best = self.prefixes(&s[i..], 1).filter(|x| self.freq[x.1] > 0).map(|(k, w)| way(self.freq[w], i + k)).reduce(|a, b| if b.0 >= a.0 { b } else { a });
            route[i] = best.unwrap_or_else(|| way(1, i + 1));
        }
        let flush = |a: usize, b: usize, out: &mut Vec<T>| {
            if b - a > 1 && self.freq(&text(&s[a..b])) == 0 {
                many(&s[a..b], out);
            } else {
                out.extend((a..b).map(|i| one(&s[i..=i])));
            }
        };
        let (mut x, mut alone) = (0, 0);
        while x < n {
            let y = route[x].1;
            if y - x > 1 {
                flush(alone, x, out);
                out.push(one(&s[x..y]));
                alone = y;
            }
            x = y;
        }
        flush(alone, n, out);
    }

    /// jieba.lcut
    pub fn cut(&self, s: &str) -> Vec<String> {
        let c: Vec<char> = s.chars().collect();
        let mut out = Vec::new();
        for (run, word) in runs(&c, |c| han(c) || c.is_ascii_alphanumeric() || "+#&._%-".contains(c)) {
            if word {
                self.walk(run, text, |s, out| self.unknown(s, out), &mut out);
            } else {
                singles(run, |s| out.push(s));
            }
        }
        out
    }

    fn unknown(&self, s: &[char], out: &mut Vec<String>) {
        for (run, chinese) in runs(s, han) {
            if chinese {
                let m = &self.cut;
                // (each state comes from two others only: a word that began ends)
                let letter = |s: u8| m.states[s as usize].as_bytes()[0];
                let all: Vec<u8> = (0..4).collect();
                let states = m.best(run, &all, |_, _| (0..4).collect(), |s| matches!(letter(s), b'E' | b'S'));
                out.extend(spans(states.iter().map(|&s| letter(s))).into_iter().map(|(a, b, _)| text(&run[a..b])));
            } else {
                // letters and digits, with a decimal and a percent sign; what stands between them
                let mut i = 0;
                let mut plain = 0;
                while i < run.len() {
                    if !run[i].is_ascii_alphanumeric() {
                        i += 1;
                        continue;
                    }
                    if plain < i {
                        out.push(text(&run[plain..i]));
                    }
                    let digits = |mut j: usize, f: fn(&char) -> bool| { while run.get(j).is_some_and(f) { j += 1; } j };
                    let mut j = digits(i, char::is_ascii_alphanumeric);
                    if run.get(j) == Some(&'.') && digits(j + 1, char::is_ascii_digit) > j + 1 {
                        j = digits(j + 1, char::is_ascii_digit);
                    }
                    if run.get(j) == Some(&'%') {
                        j += 1;
                    }
                    out.push(text(&run[i..j]));
                    (i, plain) = (j, j);
                }
                if plain < run.len() {
                    out.push(text(&run[plain..]));
                }
            }
        }
    }

    /// jieba.cut_for_search of one word: the shortest of its parts that is found first.
    pub fn first_part(&self, word: &str) -> String {
        let mut best: Option<String> = None;
        let mut take = |w: String| {
            if best.as_ref().is_none_or(|b| w.chars().count() < b.chars().count()) {
                best = Some(w);
            }
        };
        for w in self.cut(word) {
            let c: Vec<char> = w.chars().collect();
            for n in 2..=3 {
                if c.len() > n {
                    c.windows(n).map(text).filter(|g| self.freq(g) > 0).for_each(&mut take);
                }
            }
            take(w);
        }
        best.unwrap_or_default()
    }

    /// jieba.posseg.lcut: the words and their tags.
    pub fn tagged(&self, s: &str) -> Vec<(String, String)> {
        let c: Vec<char> = s.chars().collect();
        let mut out = Vec::new();
        for (run, word) in runs(&c, |c| han(c) || c.is_ascii_alphanumeric() || "+#&._".contains(c)) {
            if word {
                self.walk(run, |w| { let w = text(w); let t = self.tag(&w).to_owned(); (w, t) }, |s, out| self.unknown_tagged(s, out), &mut out);
            } else {
                singles(run, |s| out.push((s, "x".to_owned())));
            }
        }
        out
    }

    fn unknown_tagged(&self, s: &[char], out: &mut Vec<(String, String)>) {
        for (run, chinese) in runs(s, han) {
            if !chinese {
                // numbers with their points, letters and digits, signs
                let kind = |c: char| if c.is_ascii_digit() || c == '.' { "m" } else if c.is_ascii_alphabetic() { "eng" } else { "x" };
                let mut i = 0;
                while i < run.len() {
                    let k = kind(run[i]);
                    let j = i + run[i..].iter().take_while(|&&c| kind(c) == k || (k == "eng" && c.is_ascii_digit())).count();
                    out.push((text(&run[i..j]), k.to_owned()));
                    i = j;
                }
                continue;
            }
            let m = &self.tagging;
            let every = || (0..m.states.len()).map(|s| s as u8).collect::<Vec<u8>>();
            let listed = |c: char| m.of.get(&c).map(|v| v.iter().filter(|x| x.2).map(|x| x.0).collect::<Vec<u8>>()).filter(|v| !v.is_empty());
            let next = |before: &[u8], c: char| {
                let mut after = vec![false; m.states.len()];
                before.iter().flat_map(|&b| &m.steps[b as usize]).for_each(|s| after[s.0 as usize] = true);
                let both: Vec<u8> = listed(c).unwrap_or_else(every).into_iter().filter(|&s| after[s as usize]).collect();
                if !both.is_empty() {
                    return both;
                }
                let after: Vec<u8> = every().into_iter().filter(|&s| after[s as usize]).collect();
                if after.is_empty() { every() } else { after }
            };
            let states = m.best(run, &listed(run[0]).unwrap_or_else(every), next, |_| true);
            let name = |i: usize| m.states[states[i] as usize].as_str();
            out.extend(spans((0..run.len()).map(|i| name(i).as_bytes()[0])).into_iter().map(|(a, b, i)| (text(&run[a..b]), name(i)[1..].to_owned())));
        }
    }

    /// Whether a character has a reading, and which.
    fn reading(&self, c: char, v11: bool) -> Option<u16> {
        if v11 && c == '地' {
            return self.syllables.iter().position(|s| s.initial == "d" && s.end == "e5").map(|i| i as u16);
        }
        self.characters.binary_search(&(c as u32)).ok().map(|i| self.readings[i])
    }

    /// The syllables of Chinese characters: phrase by phrase, always the longest that begins there (pypinyin's own cutting).
    pub fn syllables(&self, s: &[char], v11: bool) -> Vec<Option<&Syllable>> {
        let mut out = Vec::with_capacity(s.len());
        let mut i = 0;
        while i < s.len() {
            let (n, which) = self.prefixes(&s[i..], if v11 { 6 } else { 2 }).last().map_or((1, None), |(n, w)| (n, Some(w as u32)));
            let own = which.and_then(|w| self.phrases[1].get(&w).filter(|_| !v11).or_else(|| self.phrases[0].get(&w)));
            match own {
                Some(r) => out.extend(r.iter().map(|&r| Some(&self.syllables[r as usize]))),
                None => out.extend(s[i..i + n].iter().map(|&c| self.reading(c, v11).map(|r| &self.syllables[r as usize]))),
            }
            i += n;
        }
        out
    }
}

/// What jieba does not look at: each character for itself, a line's end as one.
fn singles(run: &[char], mut put: impl FnMut(String)) {
    let mut i = 0;
    while i < run.len() {
        let n = if run[i..].starts_with(&['\r', '\n']) { 2 } else { 1 };
        put(text(&run[i..i + n]));
        i += n;
    }
}
