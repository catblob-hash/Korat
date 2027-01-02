//! English text as phonemes: what misaki does around its dictionaries (hexgrad/misaki, Apache-2.0, misaki/en.py: G2P). Its marks in
//! a text: `[word](/phonemes/)`, `[word](+1)` (stress), `[word](#a&n#)` (how a number is read).

use super::chars::{digit, letter, lower, space, upper};
use super::lexicon::{heard, stressed, Ahead, How, Lexicon, PRIMARY};
use super::{guess, tagger, tokenize, Hook, Lang, Word};

/// A word, or a part of one, on its way.
#[derive(Clone, Debug, Default)]
pub struct Token {
    pub text: String,
    pub tag: &'static str,
    pub space: String,
    pub phonemes: Option<String>,
    /// It begins a word, it does not go on with the token before.
    head: bool,
    pub alias: Option<&'static str>,
    stress: Option<f32>,
    money: Option<String>,
    flags: String,
    /// A space belongs in front of its phonemes.
    apart: bool,
}

#[cfg(test)]
impl Token {
    pub fn plain(text: &str, tag: &'static str, space: bool) -> Token {
        Token { text: text.to_owned(), tag, space: if space { " " } else { "" }.to_owned(), head: true, ..Default::default() }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Mark {
    Stress(f32),
    Sounds(String),
    Flags(String),
}

/// A marked part of a text (bytes), and the text to show for it where another stands in for it.
#[derive(Clone, Debug)]
pub struct Marked {
    pub start: usize,
    pub end: usize,
    pub mark: Mark,
    pub shown: Option<String>,
}

/// What stands for phonemes that have no word: something the tokenizer leaves whole and a tagger takes for a noun.
const STAND_IN: &str = "phoneme";

const JUNK: &str = "',-._‘’/";
const PUNCTS: &str = ";:,.!?—…\"“”";
const ENDS: &str = ";:,.!?—…";

/// The text without its marks, and what they say.
pub fn marks(text: &str, lang: Lang) -> (String, Vec<Marked>) {
    let text = text.trim_start_matches(space);
    let mut out = String::with_capacity(text.len());
    let mut marked = Vec::new();
    let mut at = 0;
    while let Some(c) = text[at..].chars().next() {
        if let Some((word, says, end)) = link(&text[at..]) {
            let start = out.len();
            out += word;
            if let Some(mark) = mark(says) {
                marked.push(Marked { start, end: out.len(), mark, shown: None });
            }
            at += end;
            continue;
        }
        if let Some(sounds) = super::slashed(text, at, lang) {
            // (each word of it is one, so that a long run can be cut)
            let whole = &text[at..at + sounds.len() + 2];
            let mut parts = whole.split_inclusive(' ').peekable();
            while let Some(p) = parts.next() {
                let word = p.trim_end_matches(' ');
                if word.is_empty() || word == "/" {
                    continue;
                }
                let start = out.len();
                out += STAND_IN;
                marked.push(Marked { start, end: out.len(), mark: Mark::Sounds(word.trim_matches('/').to_owned()), shown: Some(word.to_owned()) });
                if parts.peek().is_some_and(|p| *p != "/") {
                    out.push(' ');
                }
            }
            at += whole.len();
            continue;
        }
        out.push(c);
        at += c.len_utf8();
    }
    (out, marked)
}

/// `[word](says)` at the beginning of a text, and its length.
fn link(s: &str) -> Option<(&str, &str, usize)> {
    let (word, rest) = s.strip_prefix('[')?.split_once(']')?;
    let (says, _) = rest.strip_prefix('(')?.split_once(')')?;
    (!word.is_empty()).then_some((word, says, word.len() + says.len() + 4))
}

/// `[word](/phonemes/)` at the beginning of a text: its length, the phonemes.
pub fn given(s: &str) -> Option<(usize, String)> {
    let (_, says, n) = link(s)?;
    match mark(says)? {
        Mark::Sounds(ps) => Some((n, ps)),
        _ => None,
    }
}

fn mark(says: &str) -> Option<Mark> {
    let number = says.strip_prefix(['-', '+']).unwrap_or(says);
    if (!number.is_empty() && number.bytes().all(|b| b.is_ascii_digit())) || matches!(says, "0.5" | "+0.5" | "-0.5") {
        return says.parse().ok().map(Mark::Stress);
    }
    let within = |c: char| says.strip_prefix(c).filter(|r| r.ends_with(c)).map(|r| r.trim_matches(c).to_owned());
    within('/').map(Mark::Sounds).or_else(|| within('#').map(Mark::Flags))
}

/// The tokens of a text with their tags, cut where a mark begins and ends.
pub fn tokens(text: &str, marked: &[Marked]) -> Vec<(Token, usize)> {
    let mut spans = Vec::new();
    for t in tokenize::tokenize(text) {
        let mut from = t.start;
        let mut cuts: Vec<usize> = marked.iter().flat_map(|m| [m.start, m.end]).filter(|&p| p > t.start && p < t.end).collect();
        cuts.sort_unstable();
        for p in cuts {
            if p > from {
                spans.push((from, p, false));
                from = p;
            }
        }
        spans.push((from, t.end, t.space));
    }
    let words: Vec<&str> = spans.iter().map(|&(a, b, _)| &text[a..b]).collect();
    let spaces: Vec<bool> = spans.iter().map(|s| s.2).collect();
    let tags = tagger::tags(&words, &spaces);
    spans
        .iter()
        .enumerate()
        .map(|(i, &(a, b, s))| (Token { text: text[a..b].to_owned(), tag: tags[i], alias: tagger::said_as(&words, &tags, i), space: if s { " " } else { "" }.to_owned(), head: true, ..Default::default() }, a))
        .collect()
}

/// Several tokens as one. `said`: with their phonemes.
fn merged(tokens: &[Token], said: bool) -> Token {
    let phonemes = said.then(|| {
        let mut all = String::new();
        for t in tokens {
            let ps = t.phonemes.as_deref().unwrap_or("");
            if t.apart && !ps.is_empty() && all.chars().next_back().is_some_and(|c| !space(c)) {
                all.push(' ');
            }
            all += ps;
        }
        all
    });
    let (first, last) = (&tokens[0], &tokens[tokens.len() - 1]);
    let mut stresses: Vec<f32> = tokens.iter().filter_map(|t| t.stress).collect();
    stresses.dedup();
    let mut flags: Vec<char> = tokens.iter().flat_map(|t| t.flags.chars()).collect();
    flags.sort_unstable();
    flags.dedup();
    // (the tag of the one with the most letters, a capital counts twice)
    let weight = |t: &Token| t.text.chars().map(|c| if c.to_lowercase().eq([c]) { 1 } else { 2 }).sum::<usize>();
    let mut heaviest = first;
    for t in tokens {
        if weight(t) > weight(heaviest) {
            heaviest = t;
        }
    }
    let mut text: String = tokens[..tokens.len() - 1].iter().flat_map(|t| [t.text.as_str(), &t.space]).collect();
    text += &last.text;
    Token {
        text,
        tag: heaviest.tag,
        space: last.space.clone(),
        phonemes,
        head: first.head,
        alias: None,
        stress: if stresses.iter().all(|s| *s == stresses[0]) { stresses.first().copied() } else { None },
        money: tokens.iter().filter_map(|t| t.money.clone()).max(),
        flags: flags.into_iter().collect(),
        apart: first.apart,
    }
}

/// The parts of a token: letters, numbers, signs; at a capital in the middle too (misaki's regular expression, by hand).
pub fn parts(word: &str) -> Vec<&str> {
    let c: Vec<(usize, char)> = word.char_indices().collect();
    let n = c.len();
    let is = |i: usize, f: fn(char) -> bool| i < n && f(c[i].1);
    let quote = |c: char| "'‘’".contains(c);
    let dash = |c: char| c == '-' || c == '_';
    let digit = |c: char| digit(c).is_some();
    let run = |mut i: usize, f: fn(char) -> bool| {
        while is(i, f) {
            i += 1;
        }
        i
    };
    // digits, a comma or a point between them or in front
    let number = |mut i: usize| loop {
        if is(i, digit) {
            i += 1;
        } else if is(i, |c| c == ',' || c == '.') && is(i + 1, digit) {
            i += 2;
        } else {
            return i;
        }
    };
    // up to a small letter with a capital behind it
    let hump = |from: usize| {
        let mut a = from;
        loop {
            let mut b = a;
            loop {
                if is(b, lower) && is(b + 1, upper) {
                    return Some(b + 1);
                }
                if !(is(b, quote) && is(b + 1, letter)) {
                    break;
                }
                b += 2;
            }
            if !is(a, letter) {
                return None;
            }
            a += 1;
        }
    };
    let mut out = Vec::new();
    let mut p = 0;
    while p < n {
        let quotes = run(p, quote);
        let minus = if p == 0 && is(0, |c| c == '-') { number(1) } else { 1 };
        let e = if p == 0 && quotes > 0 {
            quotes
        } else if is(p, upper) && is(p + 1, upper) && is(p + 2, lower) {
            p + 1
        } else if minus > 1 {
            minus
        } else if number(p) > p {
            number(p)
        } else if is(p, dash) {
            run(p, dash)
        } else if quotes > p + 1 || (quotes > p && quotes == n) {
            quotes
        } else if let Some(e) = hump(p) {
            e
        } else if is(p, letter) {
            let mut e = run(p, letter);
            while is(e, quote) && is(e + 1, letter) {
                e += 2;
            }
            e
        } else if quotes > p {
            p += 1;
            continue; // (a quote alone inside is nothing)
        } else {
            p + 1
        };
        out.push(&word[c[p].0..c.get(e).map_or(word.len(), |x| x.0)]);
        p = e;
    }
    out
}

/// A token that stands alone, or parts without a space between them that make one word.
enum Group {
    One(Token),
    Many(Vec<Token>),
}

fn grouped(tokens: &[Token]) -> Vec<Group> {
    let mut words: Vec<Group> = Vec::new();
    let mut money: Option<String> = None;
    for (i, token) in tokens.iter().enumerate() {
        let mut parts: Vec<Token> = if token.phonemes.is_none() && token.alias.is_none() {
            parts(&token.text)
                .into_iter()
                .map(|t| Token { text: t.to_owned(), tag: token.tag, head: true, flags: token.flags.clone(), stress: token.stress, ..Default::default() })
                .collect()
        } else {
            vec![token.clone()]
        };
        let Some(last) = parts.last_mut() else { continue };
        last.space = token.space.clone();
        let count = parts.len();
        for j in 0..count {
            let between = |parts: &[Token]| parts[j - 1].text.ends_with(letter) && parts[j + 1].text.starts_with(letter);
            let two = j > 0 && j + 1 < count && parts[j].text == "2" && between(&parts);
            let t = &mut parts[j];
            let sign = matches!(t.text.as_str(), "$" | "£" | "€");
            if t.phonemes.is_some() || t.alias.is_some() {
            } else if t.tag == "$" && sign {
                money = Some(t.text.clone());
                t.phonemes = Some(String::new());
            } else if t.tag == ":" && matches!(t.text.as_str(), "-" | "–") {
                t.phonemes = Some("—".to_owned());
            } else if tagger::is_sign(t.tag) && !t.text.chars().all(|c| c.is_ascii_alphabetic()) {
                t.phonemes = Some(match t.tag {
                    "-LRB-" => "(".to_owned(),
                    "-RRB-" => ")".to_owned(),
                    "``" => "“".to_owned(),
                    "\"\"" | "''" => "”".to_owned(),
                    _ => t.text.chars().filter(|&c| PUNCTS.contains(c)).collect(),
                });
            } else if money.is_some() {
                if t.tag != "CD" {
                    money = None;
                } else if j + 1 == count && tokens.get(i + 1).is_none_or(|n| n.tag != "CD") {
                    t.money = money.clone();
                }
            } else if two {
                t.alias = Some("to");
            }
            let mut t = t.clone();
            if t.phonemes.is_some() || t.alias.is_some() {
                words.push(Group::One(t));
                continue;
            }
            match words.last_mut() {
                Some(Group::Many(w)) if w.last().is_some_and(|l| l.space.is_empty()) => {
                    t.head = false;
                    w.push(t);
                }
                _ => words.push(if t.space.is_empty() { Group::Many(vec![t]) } else { Group::One(t) }),
            }
        }
    }
    words
        .into_iter()
        .map(|w| match w {
            Group::Many(mut w) if w.len() == 1 => Group::One(w.remove(0)),
            w => w,
        })
        .collect()
}

fn behind(ahead: Ahead, ps: Option<&str>, t: &Token) -> Ahead {
    Ahead {
        vowel: ps.map_or(ahead.vowel, |ps| heard(ps, ahead.vowel)),
        to: matches!(t.text.as_str(), "to" | "To") || (t.text == "TO" && (t.tag == "TO" || t.tag == "IN")),
    }
}

/// The parts of one word made to fit: spaces between words and numbers, else one main stress for half of them.
fn settled(w: &mut [Token]) {
    let mut text: String = w[..w.len() - 1].iter().flat_map(|t| [t.text.as_str(), &t.space]).collect();
    text += &w[w.len() - 1].text;
    let mut kinds: Vec<u8> = text.chars().filter(|&c| !JUNK.contains(c)).map(|c| if letter(c) { 0 } else if c.is_ascii_digit() { 1 } else { 2 }).collect();
    kinds.sort_unstable();
    kinds.dedup();
    let apart = text.contains([' ', '/']) || kinds.len() > 1;
    let last = w.len() - 1;
    for (i, t) in w.iter_mut().enumerate() {
        if t.phonemes.is_none() {
            if i == last && t.text.chars().count() == 1 && ENDS.contains(t.text.as_str()) {
                t.phonemes = Some(t.text.clone());
            } else if t.text.chars().all(|c| JUNK.contains(c)) {
                t.phonemes = Some(String::new());
            }
        } else if i > 0 {
            t.apart = apart;
        }
    }
    if apart {
        return;
    }
    let weight = |ps: &str| ps.chars().map(|c| if "AIOQWYʤʧ".contains(c) { 2 } else { 1 }).sum::<usize>();
    let mut said: Vec<(bool, usize, usize)> =
        w.iter().enumerate().filter_map(|(i, t)| t.phonemes.as_deref().filter(|p| !p.is_empty()).map(|p| (p.contains(PRIMARY), weight(p), i))).collect();
    // (of a letter and a word, the word; else the lighter half, where more than half of them have a main stress)
    let softer: Vec<usize> = if said.len() == 2 && w[said[0].2].text.chars().count() == 1 {
        vec![said[1].2]
    } else if said.len() >= 2 && said.iter().filter(|s| s.0).count() > said.len().div_ceil(2) {
        said.sort_unstable();
        said[..said.len() / 2].iter().map(|s| s.2).collect()
    } else {
        Vec::new()
    };
    for i in softer {
        w[i].phonemes = w[i].phonemes.as_deref().map(|p| stressed(p, Some(-0.5)));
    }
}

/// The words of a text with their phonemes. `hook`: asked for words no dictionary has.
pub fn words(text: &str, lang: Lang, hook: Option<Hook>) -> Vec<Word> {
    let (text, marked) = marks(text, lang);
    by_tokens(tokens(&text, &marked), &marked, lang, hook)
}

pub fn by_tokens(tokens: Vec<(Token, usize)>, marked: &[Marked], lang: Lang, hook: Option<Hook>) -> Vec<Word> {
    said(marked_tokens(tokens, marked), Lexicon::of(lang == Lang::British), hook)
}

fn marked_tokens(tokens: Vec<(Token, usize)>, marked: &[Marked]) -> Vec<Token> {
    let ends: Vec<(usize, usize, bool)> = tokens.iter().map(|(t, a)| (*a, a + t.text.len(), t.text.chars().all(space))).collect();
    let mut tokens: Vec<Token> = tokens.into_iter().map(|t| t.0).collect();
    for m in marked {
        let mut first = true;
        for (t, _) in tokens.iter_mut().zip(&ends).filter(|(_, (a, b, blank))| *a < m.end && *b > m.start && !blank) {
            match &m.mark {
                Mark::Stress(s) => t.stress = Some(*s),
                Mark::Flags(f) => t.flags = f.clone(),
                Mark::Sounds(s) => {
                    t.head = first;
                    t.phonemes = Some(if first { s.clone() } else { String::new() });
                    if let Some(s) = m.shown.as_ref().filter(|_| first) {
                        t.text = s.clone();
                    }
                }
            }
            first = false;
        }
    }
    // (the tokens of one mark are one word)
    let mut out: Vec<Token> = Vec::with_capacity(tokens.len());
    for t in tokens {
        match out.last_mut() {
            Some(l) if !t.head => *l = merged(&[l.clone(), t], true),
            _ => out.push(t),
        }
    }
    out
}

fn said(tokens: Vec<Token>, lexicon: &Lexicon, hook: Option<Hook>) -> Vec<Word> {
    let mut groups = grouped(&tokens);
    let mut ahead = Ahead::default();
    let look = |t: &Token, ahead: Ahead| {
        let how = How { head: t.head, stress: t.stress, money: t.money.as_deref(), flags: &t.flags };
        lexicon.say(t.alias.unwrap_or(&t.text), t.tag, ahead, &how)
    };
    // (from the end: a word is said by what comes behind it)
    for g in groups.iter_mut().rev() {
        let w = match g {
            Group::One(t) => {
                if t.phonemes.is_none() {
                    t.phonemes = look(t, ahead).or_else(|| hook.and_then(|h| h(&t.text))).or_else(|| guess::say(t.alias.unwrap_or(&t.text), t.tag, lexicon, ahead));
                }
                ahead = behind(ahead, t.phonemes.as_deref(), t);
                continue;
            }
            Group::Many(w) => w,
        };
        let (mut left, mut right) = (0, w.len());
        let mut asked = false;
        let mut whole = None;
        while left < right {
            let one = w[left..right].iter().all(|t| t.alias.is_none() && t.phonemes.is_none()).then(|| merged(&w[left..right], false));
            let ps = one.as_ref().and_then(|t| look(t, ahead));
            if let (Some(ps), Some(t)) = (ps, &one) {
                ahead = behind(ahead, Some(&ps), t);
                w[left].phonemes = Some(ps);
                w[left + 1..right].iter_mut().for_each(|t| t.phonemes = Some(String::new()));
                right = left;
                left = 0;
            } else if left + 1 < right {
                left += 1;
            } else {
                right -= 1;
                left = 0;
                if w[right].phonemes.is_none() {
                    if w[right].text.chars().all(|c| JUNK.contains(c)) {
                        w[right].phonemes = Some(String::new());
                        continue;
                    }
                    if let Some(h) = hook.filter(|_| !asked) {
                        whole = h(&merged(w, false).text);
                        asked = true;
                        if whole.is_some() {
                            break;
                        }
                    }
                    // (somebody's name with its 's is one word)
                    let all = merged(w, false).text;
                    if all.contains(['\'', '’']) && all.chars().all(|c| letter(c) || "'’".contains(c)) {
                        whole = guess::say(&all, w[0].tag, lexicon, ahead);
                        if whole.is_some() {
                            break;
                        }
                    }
                    let ps = guess::say(&w[right].text, w[right].tag, lexicon, ahead);
                    ahead = behind(ahead, ps.as_deref(), &w[right]);
                    w[right].phonemes = ps;
                }
            }
        }
        if whole.is_some() {
            w.iter_mut().for_each(|t| t.phonemes = Some(String::new()));
            w[0].phonemes = whole;
        } else {
            settled(w);
        }
    }
    groups
        .into_iter()
        .map(|g| match g {
            Group::One(t) => t,
            Group::Many(w) => merged(&w, true),
        })
        .map(|t| Word { phonemes: t.phonemes.unwrap_or_default().replace('ɾ', "T").replace('ʔ', "t"), space: !t.space.is_empty(), text: t.text })
        .collect()
}
