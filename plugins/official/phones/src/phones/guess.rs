//! How a word is said that no dictionary has: from its letters. misaki asks espeak-ng (GPL) or a small network here; ours is a table
//! learned from misaki's own dictionaries (data/train_guess.py says how): how likely a letter with its sounds follows the ones before
//! it. The likeliest way through the word is taken. Before that, what a word is made of: letters without their accents, signs.

use super::lexicon::{stressed, Ahead, How, Lexicon, VOWELS};
use super::table::unpack;
use std::sync::LazyLock;
use unicode_normalization_alignments::UnicodeNormalization;

/// Ways through a word that are followed at once.
const WAYS: usize = 24;
const NONE: u32 = u32::MAX;
/// What a way without a main stress costs more.
const UNSTRESSED: i32 = 60;

/// One length of sequences: for each its last symbol, how unlikely that is (in twelfths of a natural logarithm), what the shorter ones
/// cost behind it (from 64), where the longer ones end.
struct Level {
    symbols: Vec<u16>,
    chances: Vec<u8>,
    weights: Vec<u8>,
    /// The end of each one's children in the next level.
    children: Vec<u32>,
}

struct Model {
    /// (its letter, its sounds), from 1.
    symbols: Vec<(char, String)>,
    /// Which have the main stress.
    main: Vec<bool>,
    levels: Vec<Level>,
}

static AMERICAN: LazyLock<Model> = LazyLock::new(|| Model::read(include_bytes!("data/guess_us.bin")));
static BRITISH: LazyLock<Model> = LazyLock::new(|| Model::read(include_bytes!("data/guess_gb.bin")));

/// A way through the first letters.
#[derive(Clone)]
struct Way {
    cost: i32,
    said: Vec<u16>,
    /// Its main stress is given.
    main: bool,
    /// The last 0, 1, 2 .. symbols as a sequence of the table.
    at: Vec<u32>,
}

impl Model {
    fn read(file: &[u8]) -> Model {
        let mut cols = unpack(file).into_iter();
        let text = String::from_utf8(cols.next().expect("symbols")).expect("text");
        let symbols: Vec<(char, String)> = text.lines().map(|l| (l.chars().next().expect("a letter"), l.chars().skip(1).filter(|c| *c != ' ').collect())).collect();
        let mut levels = vec![Level { symbols: vec![0], chances: vec![0], weights: vec![64], children: vec![] }];
        while let Some(kids) = cols.next() {
            let mut next = || cols.next().expect("a column");
            let (low, high, chances) = (next(), next(), next());
            let above = levels.last_mut().expect("the root");
            let n = kids.len() / 2;
            let mut end = 0;
            above.children = (0..n).map(|i| { end += u32::from(kids[i]) | u32::from(kids[n + i]) << 8; end }).collect();
            // (a symbol is written as the step from its neighbour)
            let mut symbols = Vec::with_capacity(low.len());
            let mut from = 0;
            for &end in &above.children {
                let mut before = -1i32;
                for i in from..end as usize {
                    before += 1 + (i32::from(low[i]) | i32::from(high[i]) << 8);
                    symbols.push(before as u16);
                }
                from = end as usize;
            }
            levels.push(Level { symbols, chances, weights: Vec::new(), children: Vec::new() });
            // (the longest have no weights)
            match cols.next() {
                Some(w) => levels.last_mut().expect("this one").weights = w,
                None => break,
            }
        }
        let main = symbols.iter().map(|s| s.1.contains('ˈ')).collect();
        Model { symbols, main, levels }
    }

    fn child(&self, level: usize, node: u32, symbol: u16) -> Option<u32> {
        let l = &self.levels[level];
        let end = *l.children.get(node as usize)? as usize;
        let from = if node == 0 { 0 } else { l.children[node as usize - 1] as usize };
        let i = self.levels[level + 1].symbols[from..end].binary_search(&symbol).ok()?;
        Some((from + i) as u32)
    }

    /// The way with one more symbol.
    fn step(&self, way: &Way, symbol: u16) -> Way {
        let mut at = vec![NONE; way.at.len()];
        at[0] = 0;
        let mut cost = None;
        let mut given = 0;
        for k in (0..way.at.len()).rev() {
            if way.at[k] == NONE {
                continue;
            }
            match self.child(k, way.at[k], symbol) {
                Some(c) => {
                    cost.get_or_insert_with(|| given + i32::from(self.levels[k + 1].chances[c as usize]));
                    if k + 1 < at.len() {
                        at[k + 1] = c;
                    }
                }
                None if cost.is_none() => given += i32::from(self.levels[k].weights[way.at[k] as usize]) - 64,
                None => {}
            }
        }
        let mut said = way.said.clone();
        said.push(symbol);
        Way { cost: way.cost + cost.unwrap_or(400), said, at, main: way.main || (symbol > 0 && self.main[symbol as usize - 1]) }
    }

    /// The sounds of a word of small letters.
    fn say(&self, word: &str) -> Option<String> {
        let start = Way { cost: 0, said: Vec::new(), main: false, at: { let mut at = vec![NONE; self.levels.len() - 1]; at[0] = 0; at[1] = self.child(0, 0, 0)?; at } };
        let mut ways = vec![start];
        for c in word.chars().rev() {
            let from = self.symbols.partition_point(|s| s.0 < c);
            let own = self.symbols[from..].iter().take_while(|s| s.0 == c).count();
            if own == 0 {
                continue;
            }
            let mut next: Vec<Way> = Vec::with_capacity(ways.len() * own);
            for w in &ways {
                // (a word has one main stress)
                next.extend((from..from + own).filter(|&s| !(w.main && self.main[s])).map(|s| self.step(w, s as u16 + 1)));
            }
            next.sort_by_key(|w| w.cost);
            // (two ways with the same end go on alike: the better one is enough)
            let mut kept: Vec<Way> = Vec::with_capacity(WAYS);
            for w in next {
                if kept.len() == WAYS {
                    break;
                }
                if !kept.iter().any(|k| k.at == w.at && k.main == w.main) {
                    kept.push(w);
                }
            }
            ways = kept;
        }
        let best = ways.iter().min_by_key(|w| self.step(w, 0).cost + if w.main { 0 } else { UNSTRESSED })?;
        Some(best.said.iter().rev().map(|&s| self.symbols[s as usize - 1].1.as_str()).collect())
    }
}

/// Makes sure that phonemes have one main stress.
fn with_stress(ps: String) -> String {
    let mut marks = ps.chars().filter(|c| *c == 'ˈ').count();
    if marks == 0 {
        return stressed(&ps, Some(if ps.contains('ˌ') { 1.0 } else { 2.0 }));
    }
    // (more than one: the last one stays)
    ps.chars()
        .map(|c| {
            if c == 'ˈ' {
                marks -= 1;
                if marks > 0 {
                    return 'ˌ';
                }
            }
            c
        })
        .collect()
}

/// A word of small letters.
fn letters(word: &str, lexicon: &Lexicon) -> Option<String> {
    let model: &Model = if lexicon.british { &BRITISH } else { &AMERICAN };
    model.say(word).filter(|ps| ps.chars().any(|c| VOWELS.contains(c))).map(with_stress)
}

/// Words that the dictionary lacks, or has as others: American, British.
const OWN: &[(&str, &str, &str)] = &[("résumé", "ɹˈɛzəmˌA", "ɹˈɛzjuːmˌA"), ("résumés", "ɹˈɛzəmˌAz", "ɹˈɛzjuːmˌAz"), ("exposé", "ˌɛkspOzˈA", "ɛkspˈQzA"), ("rosé", "ɹOzˈA", "ɹˈQzA")];

/// Signs and Greek letters by their names.
const NAMES: &[(char, &str)] = &[
    ('=', "equals"),
    ('×', "times"),
    ('÷', "divided by"),
    ('<', "less than"),
    ('>', "greater than"),
    ('≤', "at most"),
    ('≥', "at least"),
    ('±', "plus or minus"),
    ('−', "minus"),
    ('≈', "about"),
    ('~', "about"),
    ('≠', "is not"),
    ('°', "degrees"),
    ('′', "minutes"),
    ('©', "copyright"),
    ('®', "registered"),
    ('™', "trademark"),
    ('§', "section"),
    ('\\', "backslash"),
    ('¥', "yen"),
    ('₹', "rupees"),
    ('₩', "won"),
    ('¢', "cents"),
    ('√', "root"),
    ('∞', "infinity"),
    ('µ', "micro"),
    ('α', "alpha"),
    ('β', "beta"),
    ('γ', "gamma"),
    ('δ', "delta"),
    ('ε', "epsilon"),
    ('ζ', "zeta"),
    ('η', "eta"),
    ('θ', "theta"),
    ('ι', "iota"),
    ('κ', "kappa"),
    ('λ', "lambda"),
    ('μ', "mu"),
    ('ν', "nu"),
    ('ξ', "xi"),
    ('π', "pi"),
    ('ρ', "rho"),
    ('σ', "sigma"),
    ('τ', "tau"),
    ('φ', "phi"),
    ('χ', "chi"),
    ('ψ', "psi"),
    ('ω', "omega"),
];

/// A word in plain small letters: without accents, ligatures apart.
fn plain(word: &str) -> String {
    let mut out = String::new();
    for (c, _) in word.to_lowercase().nfkd() {
        match c {
            '’' | '‘' => out.push('\''),
            'ß' => out += "ss",
            'æ' => out += "ae",
            'œ' => out += "oe",
            'ø' => out.push('o'),
            'ł' => out.push('l'),
            'đ' | 'ð' => out.push('d'),
            'þ' => out += "th",
            'ı' => out.push('i'),
            c if !('\u{300}'..='\u{36f}').contains(&c) => out.push(c),
            _ => {}
        }
    }
    out
}

/// What the dictionary does not know, or nothing: a sign without a name, letters of another script.
pub fn say(text: &str, tag: &str, lexicon: &Lexicon, ahead: Ahead) -> Option<String> {
    let low = text.to_lowercase();
    if let Some(own) = OWN.iter().find(|o| o.0 == low) {
        return Some(if lexicon.british { own.2 } else { own.1 }.to_owned());
    }
    let look = |w: &str, tag: &str| lexicon.say(w, tag, ahead, &How { head: true, ..Default::default() });
    let word = plain(text);
    if word != low {
        if let Some(ps) = look(&word, tag) {
            return Some(ps);
        }
    }
    // (whose: said as one word with it)
    if let Some(ps) = word.strip_suffix("'s").and_then(|w| look(w, tag).or_else(|| say(w, tag, lexicon, ahead))) {
        return lexicon.s(&ps);
    }
    let mut out: Vec<String> = Vec::new();
    let mut rest = word.as_str();
    while let Some(c) = rest.chars().next() {
        let same = |d: char| if c.is_ascii_lowercase() { d.is_ascii_lowercase() || d == '\'' } else { c.is_ascii_digit() && d.is_ascii_digit() };
        let n = rest.find(|d| !same(d)).unwrap_or(rest.len()).max(c.len_utf8());
        let (part, more) = rest.split_at(n);
        rest = more;
        if c.is_ascii_lowercase() {
            let w = part.trim_end_matches('\'');
            // (no vowel: nobody says that as a word)
            let known = if w == word { None } else { look(w, "NN") };
            let by_letters = || (!w.contains(['a', 'e', 'i', 'o', 'u', 'y'])).then(|| lexicon.letters(w)).flatten();
            out.extend(known.or_else(by_letters).or_else(|| letters(w, lexicon)));
        } else if c.is_ascii_digit() {
            out.extend(look(part, "CD"));
        } else if let Some((_, name)) = NAMES.iter().find(|n| n.0 == c) {
            out.extend(name.split(' ').filter_map(|w| look(w, "NN")));
        }
    }
    (!out.is_empty()).then(|| out.join(" "))
}

#[cfg(test)]
pub fn measure(file: &[u8], pairs: &[(String, String)]) -> (f64, f64, Vec<(String, String, String)>) {
    let model = Model::read(file);
    let split = |s: &str| {
        let mut out: Vec<String> = Vec::new();
        let mut mark = String::new();
        for c in s.chars() {
            match c {
                'ˈ' | 'ˌ' => mark.push(c),
                'ː' => out.last_mut().expect("a vowel").push(c),
                _ => {
                    out.push(format!("{mark}{c}"));
                    mark.clear();
                }
            }
        }
        out
    };
    let (mut right, mut wrong, mut total) = (0, 0, 0);
    let mut bad = Vec::new();
    for (w, want) in pairs {
        let got = model.say(w).unwrap_or_default();
        let (a, b) = (split(want), split(&got));
        let mut d: Vec<usize> = (0..=b.len()).collect();
        for (i, x) in a.iter().enumerate() {
            let mut n = vec![i + 1];
            for (j, y) in b.iter().enumerate() {
                n.push((d[j] + (x != y) as usize).min(d[j + 1] + 1).min(n[j] + 1));
            }
            d = n;
        }
        wrong += d[b.len()];
        total += a.len();
        right += (*want == got) as usize;
        if *want != got {
            bad.push((w.clone(), want.clone(), got));
        }
    }
    (right as f64 / pairs.len() as f64, 1.0 - wrong as f64 / total as f64, bad)
}
