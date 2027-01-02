//! misaki's English dictionaries and what it makes of words with them (hexgrad/misaki, Apache-2.0, misaki/en.py: Lexicon): stress,
//! the endings -s -ed -ing, words of capitals said by their letters, numbers, money.

use super::chars::{digit, is_low, is_up, letter};
use super::numbers::{cardinal, decimal, ordinal, spelled, year};
use super::table::{unpack, Strings};
use std::sync::LazyLock;
use unicode_normalization_alignments::UnicodeNormalization;

/// The phonemes in the tables' order (data/pack.py), and the tags of readings.
const PHONES: &str = "AIOQWYabdfhijklmnpstuvwzæðŋɑɒɔəɛɜɡɪɹɾʃʊʌʒʤʧˈˌːθᵊᵻʔ";
const TAGS: [&str; 10] = ["DEFAULT", "NOUN", "VERB", "ADJ", "ADV", "None", "VBD", "VBN", "VBP", "DT"];

pub const VOWELS: &str = "AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻ";
pub const PRIMARY: char = 'ˈ';
pub const SECONDARY: char = 'ˌ';
const TAUS: &str = "AIOWYiuæɑəɛɪɹʊʌ";

const MONEY: [(&str, &str, &str); 3] = [("$", "dollar", "cent"), ("£", "pound", "pence"), ("€", "euro", "cent")];

/// What is known of the words behind one.
#[derive(Clone, Copy, Default)]
pub struct Ahead {
    /// Whether the next one begins with a vowel; none: the end of a phrase.
    pub vowel: Option<bool>,
    /// It is "to".
    pub to: bool,
}

pub struct Lexicon {
    pub british: bool,
    words: Strings,
    gold: Vec<bool>,
    sounds: Strings,
}

static AMERICAN: LazyLock<Lexicon> = LazyLock::new(|| Lexicon::load(false, include_bytes!("data/us.bin")));
static BRITISH: LazyLock<Lexicon> = LazyLock::new(|| Lexicon::load(true, include_bytes!("data/gb.bin")));

fn spoken(sounds: &[u8]) -> String {
    static CHARS: LazyLock<Vec<char>> = LazyLock::new(|| PHONES.chars().collect());
    sounds.iter().map(|&b| CHARS[b as usize - 1]).collect()
}

/// The phonemes with more or less weight: below -1 none, -1 only the secondary one, 0 to 1 at least that, above 1 the primary one.
pub fn stressed(ps: &str, stress: Option<f32>) -> String {
    let Some(s) = stress else { return ps.to_owned() };
    let (first, second) = (ps.contains(PRIMARY), ps.contains(SECONDARY));
    // (a mark goes in front of the vowel it is for)
    let begin = |mark: char| match ps.find(|c| VOWELS.contains(c)) {
        Some(v) => format!("{}{mark}{}", &ps[..v], &ps[v..]),
        None => ps.to_owned(),
    };
    if s < -1.0 {
        ps.replace([PRIMARY, SECONDARY], "")
    } else if s == -1.0 || ((s == 0.0 || s == -0.5) && first) {
        ps.replace(SECONDARY, "").replace(PRIMARY, "ˌ")
    } else if (s == 0.0 || s == 0.5 || s == 1.0) && !first && !second {
        begin(SECONDARY)
    } else if s >= 1.0 && !first && second {
        ps.replace(SECONDARY, "ˈ")
    } else if s > 1.0 && !first && !second {
        begin(PRIMARY)
    } else {
        ps.to_owned()
    }
}

/// The class a tag belongs to.
fn parent(tag: &str) -> &str {
    match tag {
        t if t.starts_with("VB") => "VERB",
        t if t.starts_with("NN") => "NOUN",
        t if t.starts_with("ADV") || t.starts_with("RB") => "ADV",
        t if t.starts_with("ADJ") || t.starts_with("JJ") => "ADJ",
        t => t,
    }
}

fn digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

fn symbol(word: &str) -> Option<&'static str> {
    Some(match word {
        "%" => "percent",
        "&" => "and",
        "+" => "plus",
        "@" => "at",
        _ => return None,
    })
}

/// A word without its first `n` letters.
fn behind(word: &str, n: usize) -> &str {
    word.char_indices().nth(n).map_or("", |(i, _)| &word[i..])
}

impl Lexicon {
    pub fn of(british: bool) -> &'static Lexicon {
        if british { &BRITISH } else { &AMERICAN }
    }

    fn load(british: bool, file: &[u8]) -> Lexicon {
        let [ws, w, runs, ps, p]: [Vec<u8>; 5] = unpack(file).try_into().expect("five columns");
        let mut gold = Vec::with_capacity(ws.len());
        for (i, r) in runs.as_chunks::<3>().0.iter().enumerate() {
            let n = u32::from_le_bytes([r[0], r[1], r[2], 0]) as usize;
            gold.extend(std::iter::repeat_n(i % 2 == 0, n));
        }
        Lexicon { british, words: Strings::front_coded(&ws, &w, b'\n'), gold, sounds: Strings::front_coded(&ps, &p, 0) }
    }

    /// A word's reading in one of the two dictionaries; a word written small stands for the same with a capital, and the other way round.
    fn entry(&self, word: &str, gold: bool) -> Option<&[u8]> {
        if !word.is_ascii() {
            return None;
        }
        let find = |w: &str| self.words.find(w.as_bytes()).filter(|&i| self.gold[i] == gold);
        let i = find(word).or_else(|| {
            let low = word.to_ascii_lowercase();
            if word.len() < 2 {
                return None;
            }
            let mut cap = low.clone();
            cap[..1].make_ascii_uppercase();
            if low == cap {
                None
            } else if word == cap {
                find(&low)
            } else if word == low {
                find(&cap)
            } else {
                None
            }
        })?;
        Some(self.sounds.get(i))
    }

    /// Whether a word stands in one of the dictionaries as it is written, small; or with its capital.
    pub fn has_small(&self, low: &str) -> bool {
        self.words.find(low.as_bytes()).is_some()
    }

    pub fn has_name(&self, name: &str) -> bool {
        self.words.find(name.as_bytes()).is_some()
    }

    /// Whether the dictionary says a word written small, with its ending if need be.
    pub fn says(&self, low: &str) -> bool {
        self.is_gold(low) || self.is_silver(low) || self.with_s(low, None, None, None).is_some() || self.with_ed(low, None, None, None).is_some() || self.with_ing(low, None, None, None).is_some()
    }

    pub fn is_gold(&self, word: &str) -> bool {
        self.entry(word, true).is_some()
    }

    pub fn is_silver(&self, word: &str) -> bool {
        self.entry(word, false).is_some()
    }

    /// The readings of a word by tag, where it has several: what a tag is worth looking for.
    pub fn readings(&self, word: &str) -> Vec<(&'static str, Option<String>)> {
        match self.entry(word, true) {
            Some(e) if e.first().is_some_and(|&b| b >= 128) => by_tag(e).map(|(t, p)| (t, p.map(spoken))).collect(),
            _ => Vec::new(),
        }
    }

    /// A word of capitals by its letters, the last one stressed.
    pub fn letters(&self, word: &str) -> Option<String> {
        let mut ps = String::new();
        for c in word.chars().filter(|&c| letter(c)) {
            ps += &spoken(self.entry(c.to_uppercase().to_string().as_str(), true)?);
        }
        let ps = stressed(&ps, Some(0.0));
        Some(match ps.rsplit_once(SECONDARY) {
            Some((a, b)) => format!("{a}{PRIMARY}{b}"),
            None => ps,
        })
    }

    fn known(&self, word: &str) -> bool {
        if self.is_gold(word) || symbol(word).is_some() || self.is_silver(word) {
            return true;
        }
        if word.is_empty() || !word.bytes().all(|b| b.is_ascii_alphabetic()) {
            return false;
        }
        word.len() == 1 || (is_up(word) && self.is_gold(&word.to_ascii_lowercase())) || is_up(&word[1..])
    }

    fn lookup(&self, word: &str, tag: Option<&str>, stress: Option<f32>, ahead: Option<Ahead>) -> Option<String> {
        let mut low = None;
        let mut name = false;
        if is_up(word) && !self.is_gold(word) {
            low = Some(word.to_lowercase());
            name = tag == Some("NNP");
        }
        let word = low.as_deref().unwrap_or(word);
        let entry = self.entry(word, true).or_else(|| if name { None } else { self.entry(word, false) });
        let ps = entry.and_then(|e| {
            if e.first().is_none_or(|&b| b < 128) {
                return Some(spoken(e));
            }
            let of = |tag: &str| by_tag(e).find(|(t, _)| *t == tag);
            let last = ahead.is_some_and(|a| a.vowel.is_none());
            let r = if last { of("None") } else { None };
            let r = r.or_else(|| if last && of("None").is_some() { None } else { tag.and_then(|t| of(t).or_else(|| of(parent(t)))) });
            r.or_else(|| of("DEFAULT")).and_then(|(_, p)| p.map(spoken))
        });
        if ps.as_ref().is_none_or(|p| name && !p.contains(PRIMARY)) {
            if let Some(l) = self.letters(word) {
                return Some(l);
            }
        }
        ps.map(|p| stressed(&p, stress))
    }

    fn special(&self, word: &str, tag: &str, stress: Option<f32>, ahead: Ahead) -> Option<String> {
        let some = |s: &str| Some(s.to_owned());
        let noun = tag.starts_with("NN");
        match word {
            "." if tag == "ADD" => return self.lookup("dot", None, Some(-0.5), Some(ahead)),
            "/" if tag == "ADD" => return self.lookup("slash", None, Some(-0.5), Some(ahead)),
            _ => {}
        }
        if let Some(s) = symbol(word) {
            return self.lookup(s, None, None, Some(ahead));
        }
        let plain = word.trim_matches('.');
        if plain.contains('.') && word.chars().all(|c| c == '.' || letter(c)) && word.split('.').all(|p| p.chars().count() < 3) {
            return self.letters(word);
        }
        match word {
            "a" | "A" => some(if tag == "DT" { "ɐ" } else { "ˈA" }),
            "am" | "Am" | "AM" => {
                if noun {
                    self.letters(word)
                } else if ahead.vowel.is_none() || word != "am" || stress.is_some_and(|s| s > 0.0) {
                    self.entry("am", true).map(spoken)
                } else {
                    some("ɐm")
                }
            }
            "AN" if noun => self.letters(word),
            "an" | "An" | "AN" => some("ɐn"),
            "I" if tag == "PRP" => some("ˌI"),
            "by" | "By" | "BY" if parent(tag) == "ADV" => some("bˈI"),
            "to" | "To" => self.to(ahead),
            "TO" if tag == "TO" || tag == "IN" => self.to(ahead),
            "in" | "In" => some(if ahead.vowel.is_none() || tag != "IN" { "ˈɪn" } else { "ɪn" }),
            "IN" if tag != "NNP" => some(if ahead.vowel.is_none() || tag != "IN" { "ˈɪn" } else { "ɪn" }),
            "the" | "The" => some(if ahead.vowel == Some(true) { "ði" } else { "ðə" }),
            "THE" if tag == "DT" => some(if ahead.vowel == Some(true) { "ði" } else { "ðə" }),
            "used" | "Used" | "USED" => {
                let as_was = (tag == "VBD" || tag == "JJ") && ahead.to;
                let all = self.readings("used");
                all.iter().find(|r| r.0 == if as_was { "VBD" } else { "DEFAULT" }).and_then(|r| r.1.clone())
            }
            w if tag == "IN" && matches!(w.to_ascii_lowercase().as_str(), "vs" | "vs.") => self.lookup("versus", None, None, Some(ahead)),
            _ => None,
        }
    }

    fn to(&self, ahead: Ahead) -> Option<String> {
        match ahead.vowel {
            None => self.entry("to", true).map(spoken),
            Some(v) => Some(if v { "tʊ" } else { "tə" }.to_owned()),
        }
    }

    /// The ending -s behind a word's phonemes; also -ed, -ing. None: nothing there to put it behind.
    pub fn s(&self, stem: &str) -> Option<String> {
        let c = stem.chars().next_back()?;
        Some(if "ptkfθ".contains(c) {
            format!("{stem}s")
        } else if "szʃʒʧʤ".contains(c) {
            format!("{stem}{}z", if self.british { 'ɪ' } else { 'ᵻ' })
        } else {
            format!("{stem}z")
        })
    }

    fn ed(&self, stem: &str) -> Option<String> {
        let mut back = stem.chars().rev();
        let c = back.next()?;
        Some(if "pkfθʃsʧ".contains(c) {
            format!("{stem}t")
        } else if c == 'd' {
            format!("{stem}{}d", if self.british { 'ɪ' } else { 'ᵻ' })
        } else if c != 't' {
            format!("{stem}d")
        } else {
            match back.next() {
                Some(b) if !self.british && TAUS.contains(b) => format!("{}ɾᵻd", &stem[..stem.len() - 1]),
                Some(_) if !self.british => format!("{stem}ᵻd"),
                _ => format!("{stem}ɪd"),
            }
        })
    }

    fn ing(&self, stem: &str) -> Option<String> {
        let mut back = stem.chars().rev();
        let c = back.next()?;
        if self.british {
            if "əː".contains(c) {
                return None;
            }
        } else if c == 't' && back.next().is_some_and(|b| TAUS.contains(b)) {
            return Some(format!("{}ɾɪŋ", &stem[..stem.len() - 1]));
        }
        Some(format!("{stem}ɪŋ"))
    }

    fn with_s(&self, word: &str, tag: Option<&str>, stress: Option<f32>, ahead: Option<Ahead>) -> Option<String> {
        let n = word.chars().count();
        let one = word.strip_suffix('s').filter(|_| n > 2)?;
        let stem = if !word.ends_with("ss") && self.known(one) {
            one.to_owned()
        } else if let Some(w) = word.strip_suffix("'s").or_else(|| word.strip_suffix("es").filter(|_| n > 4 && !word.ends_with("ies"))).filter(|w| self.known(w)) {
            w.to_owned()
        } else {
            word.strip_suffix("ies").filter(|_| n > 4).map(|w| format!("{w}y")).filter(|w| self.known(w))?
        };
        self.s(&self.lookup(&stem, tag, stress, ahead)?)
    }

    fn with_ed(&self, word: &str, tag: Option<&str>, stress: Option<f32>, ahead: Option<Ahead>) -> Option<String> {
        let n = word.chars().count();
        let one = word.strip_suffix('d').filter(|_| n > 3)?;
        let stem = if !word.ends_with("dd") && self.known(one) { one } else { word.strip_suffix("ed").filter(|w| n > 4 && !word.ends_with("eed") && self.known(w))? };
        self.ed(&self.lookup(stem, tag, stress, ahead)?)
    }

    fn with_ing(&self, word: &str, tag: Option<&str>, stress: Option<f32>, ahead: Option<Ahead>) -> Option<String> {
        let n = word.chars().count();
        let one = word.strip_suffix("ing").filter(|_| n > 4)?;
        let with_e = format!("{one}e");
        let stem = if n > 5 && self.known(one) {
            one
        } else if self.known(&with_e) {
            &with_e
        } else {
            // (a letter doubled in front of the ending: running, picnicking)
            let mut back = one.chars().rev();
            let (last, before) = (back.next()?, back.next()?);
            let twice = (last == before && "bcdgklmnprstvxz".contains(last)) || (last == 'k' && before == 'c');
            one.strip_suffix(last).filter(|w| n > 5 && twice && self.known(w))?
        };
        self.ing(&self.lookup(stem, tag, stress, ahead)?)
    }

    fn word(&self, word: &str, tag: &str, stress: Option<f32>, ahead: Ahead) -> Option<String> {
        if let Some(ps) = self.special(word, tag, stress, ahead) {
            return Some(ps);
        }
        let (t, a) = (Some(tag), Some(ahead));
        let low = word.to_lowercase();
        let mut word = word;
        let n = word.chars().count();
        if n > 1
            && word != low
            && word.chars().all(|c| c == '\'' || letter(c))
            && word.chars().any(letter)
            && (tag != "NNP" || n > 7)
            && !self.is_gold(word)
            && !self.is_silver(word)
            && (is_up(word) || is_low(behind(word, 1)))
            && (self.is_gold(&low) || self.is_silver(&low) || [self.with_s(&low, t, stress, a), self.with_ed(&low, t, stress, a), self.with_ing(&low, t, stress, a)].iter().any(Option::is_some))
        {
            word = &low;
        }
        if self.known(word) {
            return self.lookup(word, t, stress, a);
        }
        if let Some(w) = word.strip_suffix("s'").map(|w| format!("{w}'s")).filter(|w| self.known(w)) {
            return self.lookup(&w, t, stress, a);
        }
        if let Some(w) = word.strip_suffix('\'').filter(|w| self.known(w)) {
            return self.lookup(w, t, stress, a);
        }
        self.with_s(word, t, stress, a).or_else(|| self.with_ed(word, t, stress, a)).or_else(|| self.with_ing(word, t, stress.or(Some(0.5)), a))
    }

    /// A number's words, said. `head`: it begins a word; `flags`: "a" one -> a, "&" with its "and", "n" with an 'n for it.
    fn number(&self, word: &str, money: Option<&str>, head: bool, flags: &str) -> Option<String> {
        let cut = word.trim_end_matches(|c: char| c.is_ascii_lowercase() || c == '\'').len();
        let (mut word, suffix) = word.split_at(cut);
        let mut out: Vec<String> = Vec::new();
        let plain = |w: &str| self.lookup(w, None, None, None);
        if let Some(w) = word.strip_prefix('-') {
            out.extend(plain("minus"));
            word = w;
        }
        let signed = !out.is_empty();
        let say = |out: &mut Vec<String>, words: &str, first: bool| {
            let parts: Vec<&str> = words.split(|c: char| !c.is_ascii_lowercase()).filter(|w| !w.is_empty()).collect();
            for (i, w) in parts.iter().enumerate() {
                if *w != "and" || flags.contains('&') {
                    if first && i == 0 && parts.len() > 1 && *w == "one" && flags.contains('a') {
                        out.push("ə".to_owned());
                    } else {
                        out.extend(self.lookup(w, None, if *w == "point" { Some(-2.0) } else { None }, None));
                    }
                } else if flags.contains('n') {
                    if let Some(l) = out.last_mut() {
                        *l += "ən";
                    }
                }
            }
        };
        let each = |out: &mut Vec<String>, n: &str| n.bytes().for_each(|b| say(out, &spelled(&(b as char).to_string()), false));
        let nth = matches!(suffix, "st" | "nd" | "rd" | "th");
        let joined = word.replace(',', "");
        let points = word.matches('.').count();
        let unit = MONEY.iter().find(|m| Some(m.0) == money);
        if digits(word) && nth {
            say(&mut out, &ordinal(word), true);
        } else if !signed && word.len() == 4 && unit.is_none() && digits(word) {
            say(&mut out, &year(word), true);
        } else if !head && points == 0 {
            let n = joined.as_str();
            if n.starts_with('0') || n.len() > 3 {
                each(&mut out, n);
            } else if n.len() == 3 && !n.ends_with("00") {
                say(&mut out, &cardinal(&n[..1]), true);
                if &n[1..2] == "0" {
                    out.extend(self.lookup("O", None, Some(-2.0), None));
                    say(&mut out, &cardinal(&n[2..]), false);
                } else {
                    say(&mut out, &cardinal(&n[1..]), false);
                }
            } else {
                say(&mut out, &cardinal(n), true);
            }
        } else if points > 1 || !head {
            for (i, n) in joined.split('.').enumerate().filter(|(_, n)| !n.is_empty()) {
                if n.starts_with('0') || (n.len() != 2 && n[1..].contains(|c| c != '0')) {
                    each(&mut out, n);
                } else {
                    say(&mut out, &cardinal(n), i == 0);
                }
            }
        } else if let Some((_, whole, part)) = unit.filter(|_| word.split_once('.').is_none_or(|(_, cents)| cents.len() < 3)) {
            let mut pairs: Vec<(&str, &str)> = joined.split('.').map(|n| n.trim_start_matches('0')).zip([*whole, *part]).collect();
            if pairs.len() > 1 {
                if pairs[1].0.is_empty() {
                    pairs.pop();
                } else if pairs[0].0.is_empty() {
                    pairs.remove(0);
                }
            }
            for (i, (n, unit)) in pairs.into_iter().enumerate() {
                if i > 0 {
                    out.extend(plain("and"));
                }
                say(&mut out, &cardinal(n), i == 0);
                out.extend(if n != "1" && unit != "pence" { self.with_s(&format!("{unit}s"), None, None, None) } else { plain(unit) });
            }
        } else {
            let words = match joined.strip_prefix('.') {
                _ if points == 0 && nth => ordinal(&joined),
                _ if points == 0 => cardinal(&joined),
                Some(n) => format!("point {}", spelled(n)),
                None => decimal(&joined),
            };
            say(&mut out, &words, true);
        }
        if out.is_empty() {
            return None;
        }
        let all = out.join(" ");
        match suffix {
            "s" | "'s" => self.s(&all),
            "ed" | "'d" => self.ed(&all),
            "ing" => self.ing(&all),
            _ => Some(all),
        }
    }

    /// A word's phonemes, or none: it is not known. `money`: the sign that stood in front of it.
    pub fn say(&self, text: &str, tag: &str, ahead: Ahead, how: &How) -> Option<String> {
        let word = text.replace(['‘', '’'], "'");
        let word: String = if word.is_ascii() { word } else { word.nfkc().map(|(c, _)| digit(c).and_then(|d| char::from_digit(d, 10)).unwrap_or(c)).collect() };
        let stress = if is_low(&word) {
            None
        } else if is_up(&word) {
            Some(2.0)
        } else {
            Some(0.5)
        };
        if let Some(ps) = self.word(&word, tag, stress, ahead) {
            let unit = MONEY.iter().find(|m| Some(m.0) == how.money).and_then(|m| self.with_s(&format!("{}s", m.1), None, None, None));
            let ps = match unit {
                Some(u) => format!("{ps} {u}"),
                None => ps,
            };
            return Some(stressed(&ps, how.stress));
        }
        if is_number(&word, how.head) {
            return self.number(&word, how.money, how.head, how.flags).map(|ps| stressed(&ps, how.stress));
        }
        None
    }
}

/// What a word's place and marks say about how to read it.
#[derive(Default)]
pub struct How<'a> {
    pub head: bool,
    pub stress: Option<f32>,
    pub money: Option<&'a str>,
    pub flags: &'a str,
}

fn is_number(word: &str, head: bool) -> bool {
    if !word.bytes().any(|b| b.is_ascii_digit()) {
        return false;
    }
    let word = ["ing", "'d", "ed", "'s", "st", "nd", "rd", "th", "s"].iter().find_map(|s| word.strip_suffix(s)).unwrap_or(word);
    word.char_indices().all(|(i, c)| c.is_ascii_digit() || c == ',' || c == '.' || (head && i == 0 && c == '-'))
}

/// The readings of an entry that has several: (tag, phonemes; none: say the letters).
fn by_tag(entry: &[u8]) -> impl Iterator<Item = (&'static str, Option<&[u8]>)> {
    entry.chunk_by(|_, b| *b < 128).map(|e| (TAGS[e[0] as usize - 128], if e[1..] == [0x7f] { None } else { Some(&e[1..]) }))
}

/// Phonemes with a vowel, or a sound between two, or a mark: what comes next, as the word in front of it hears it.
pub fn heard(ps: &str, before: Option<bool>) -> Option<bool> {
    const CONSONANTS: &str = "bdfhjklmnpstvwzðŋɡɹɾʃʒʤʧθ";
    for c in ps.chars() {
        if ";:,.!?—…".contains(c) {
            return None;
        }
        if VOWELS.contains(c) {
            return Some(true);
        }
        if CONSONANTS.contains(c) {
            return Some(false);
        }
    }
    before
}
