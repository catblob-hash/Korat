//! Text as phonemes, for Kokoro-82M: what its own code does before its network sees anything (hexgrad/misaki and hexgrad/kokoro,
//! both Apache-2.0: misaki/{en,zh,zh_frontend,tone_sandhi,transcription,cutlet}.py, kokoro/pipeline.py), with the parts of spaCy, jieba,
//! pypinyin and cn2an it stands on. Two things are our own, because nobody's code or weights for them can be shipped: the tags
//! of English words (tagger.rs) and how a word is said that no dictionary has (guess.rs). Texts are counted in code points.
//!
//! In a text of any language `/həlˈO wˈɜɹld/` is phonemes as they stand, and misaki's `[word](/phonemes/)`. Kokoro takes those of Spanish, French, Hindi, Italian and Portuguese from
//! espeak-ng, which is GPL: here they are read by rules of our own (latin.rs, french.rs, hindi.rs).

mod chars;
mod chinese;
mod english;
mod french;
mod guess;
mod hindi;
mod japanese;
mod jieba;
mod latin;
mod lexicon;
mod numbers;
mod table;
mod tagger;
mod tagger_words;
#[cfg(test)]
mod tests;
mod tokenize;

use anyhow::{bail, Result};
use chars::{letter, space, strip};

/// The languages of Kokoro's voices. Chinese11: the voices of Kokoro-82M-v1.1-zh, taught with other symbols.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lang {
    American,
    British,
    Chinese,
    Chinese11,
    Japanese,
    Spanish,
    French,
    Hindi,
    Italian,
    Portuguese,
}

/// Asked for a word that no dictionary has.
pub type Hook<'a> = &'a dyn Fn(&str) -> Option<String>;

/// What the network is given at once.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Piece {
    pub text: String,
    /// At most `MOST` of them.
    pub phonemes: String,
    /// English only, as in the official code: with them the lengths of the phonemes tell when a word is said.
    pub words: Vec<Word>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Word {
    pub text: String,
    pub phonemes: String,
    /// A space stands behind it, in the text and in the phonemes.
    pub space: bool,
}

/// Phonemes the network takes at once.
pub const MOST: usize = 510;

const SIGNS: &str = ";:,.!?—…\"()“” ";
/// The network's symbols besides `SIGNS`: Kokoro-82M's, and v1.1-zh's.
const SYMBOLS: &str = "\u{303}ʣʥʦʨᵝꭧAIOQSTWYᵊabcdefhijklmnopqrstuvwxyzɑɐɒæβɔɕçɖðʤəɚɛɜɟɡɥɨɪʝɯɰŋɳɲɴøɸθœɹɾɻʁɽʂʃʈʧʊʋʌɣɤχʎʒʔˈˌːʰʲ↓→↗↘ᵻ";
const SYMBOLS_11: &str = "/\u{303}ʣʥʦʨᵝㄓAIㄅOㄆQRSTㄇㄈWㄉYᵊabcdefㄊhijklmnopqrstuvwxyzɑɐɒæㄋㄌβɔɕçㄍɖðʤəㄎㄦɛɜㄏㄐɟㄑɡㄒㄔㄕㄗㄘㄙ月ㄚɨɪʝㄛㄝㄞㄟㄠㄡɯɰŋɳɲɴøㄢɸθœㄣㄤɹㄥɾㄖㄧʁɽʂʃʈʧㄨʊʋㄩʌɣㄜㄭχʎ十压言ʒʔ阳要阴应用又中ˈˌː穵外万ʰ王ʲ为文瓮我35124元云ᵻ";

impl Lang {
    /// The language of a voice, by its name ("af_heart"); `v11`: a voice of Kokoro-82M-v1.1-zh.
    pub fn of_voice(voice: &str, v11: bool) -> Option<Lang> {
        Some(match voice.chars().next()?.to_ascii_lowercase() {
            'a' => Lang::American,
            'b' => Lang::British,
            'z' if v11 => Lang::Chinese11,
            'z' => Lang::Chinese,
            'j' => Lang::Japanese,
            'e' => Lang::Spanish,
            'f' => Lang::French,
            'h' => Lang::Hindi,
            'i' => Lang::Italian,
            'p' => Lang::Portuguese,
            _ => return None,
        })
    }

    fn is_symbol(self, c: char) -> bool {
        SIGNS.contains(c) || if self == Lang::Chinese11 { SYMBOLS_11 } else { SYMBOLS }.contains(c)
    }
}

/// The phonemes between two slashes that begin at `at`: they stand on their own, there is no slash and no foreign symbol in them.
fn slashed(text: &str, at: usize, lang: Lang) -> Option<&str> {
    let inside = text[at..].strip_prefix('/')?;
    let inside = &inside[..inside.find('/')?];
    let opens = |c: char| space(c) || "([{<\"'“‘«「『《〈【（［—–".contains(c);
    let closes = |c: char| space(c) || (c != '/' && !letter(c) && !c.is_numeric() && c != '_');
    let before = text[..at].chars().next_back().is_none_or(opens);
    let behind = text[at + inside.len() + 2..].chars().next().is_none_or(closes);
    let bare = !inside.starts_with(space) && !inside.ends_with(space) && inside.chars().any(char::is_alphabetic);
    (before && behind && bare && inside.chars().all(|c| lang.is_symbol(c))).then_some(inside)
}

/// A text as what the network is given, piece by piece: its lines, and what of a line is too long, cut behind its punctuation.
/// `hook`: asked first for English words that no dictionary has; without it, or where it gives none, they are said by our own rules.
pub fn pieces(text: &str, lang: Lang, hook: Option<Hook>) -> Result<Vec<Piece>> {
    let mut out = Vec::new();
    for line in strip(text).split('\n').map(|l| l.trim_end_matches('\r')).filter(|l| !strip(l).is_empty()) {
        match lang {
            Lang::American | Lang::British => cut(english::words(line, lang, hook), &mut out),
            _ => others(line, lang, hook, &mut out)?,
        }
    }
    Ok(out)
}

// ------------------------------------------------------------------ the other languages

/// Stands for the n-th run of phonemes in a line: characters nobody writes.
const RUNS: u32 = 0xF0000;

/// A line in pieces of 400 characters at most, whole sentences, as Kokoro cuts them. Where that gives more phonemes than the
/// network takes, Kokoro leaves out the rest; here the piece is cut again.
fn others(line: &str, lang: Lang, hook: Option<Hook>, out: &mut Vec<Piece>) -> Result<()> {
    const LONG: usize = 400;
    // (as they are written, and their phonemes)
    let mut runs: Vec<(&str, String)> = Vec::new();
    let mut c: Vec<char> = Vec::new();
    let mut at = 0;
    while let Some(x) = line[at..].chars().next() {
        if let Some((n, sounds)) = slashed(line, at, lang).map(|r| (r.len() + 2, r.to_owned())).or_else(|| english::given(&line[at..])) {
            c.extend(char::from_u32(RUNS + runs.len() as u32));
            runs.push((&line[at..at + n], sounds));
            at += n;
        } else {
            if (x as u32) < RUNS {
                c.push(x);
            }
            at += x.len_utf8();
        }
    }
    check(&c, lang)?;
    // sentences with their full stops
    let stop = |c: char| matches!(c, '.' | '!' | '?');
    let mut chunks: Vec<Vec<char>> = Vec::new();
    let mut now: Vec<char> = Vec::new();
    for s in c.chunk_by(|a, b| !(stop(*a) && !stop(*b))) {
        if now.len() + s.len() > LONG && !now.is_empty() {
            chunks.push(std::mem::take(&mut now));
        }
        now.extend(s);
    }
    chunks.push(now);
    for c in chunks {
        fitted(&c, &runs, lang, hook, out);
    }
    Ok(())
}

/// Text that cannot be said in this language is told, not left out.
fn check(c: &[char], lang: Lang) -> Result<()> {
    let text: String = c.iter().filter(|&&c| (c as u32) < RUNS).collect();
    match lang {
        Lang::Chinese | Lang::Chinese11 => {}
        Lang::Japanese => {
            if let Some(k) = japanese::kanji(&text) {
                bail!("Japanese is read from kana only: write \"{k}\" in hiragana or katakana");
            }
        }
        Lang::Spanish | Lang::Italian | Lang::Portuguese | Lang::French => {
            if let Some(w) = text.to_lowercase().split(space).find(|w| w.chars().any(|c| c.is_alphabetic() && !latin::known(c))) {
                bail!("{lang:?} is read from Latin letters: write \"{w}\" so, or in IPA between slashes, as in /ˈola/");
            }
        }
        Lang::Hindi => {
            if let Some(w) = text.split(space).find(|w| w.chars().any(|c| c.is_alphabetic() && !hindi::is_letter(c))) {
                bail!("Hindi is read from Devanagari: write \"{w}\" so, or in IPA between slashes, as in /nəmˈəsteː/");
            }
        }
        // (English goes another way)
        Lang::American | Lang::British => {}
    }
    Ok(())
}

fn fitted(c: &[char], runs: &[(&str, String)], lang: Lang, hook: Option<Hook>, out: &mut Vec<Piece>) {
    let ps = said(c, runs, lang, hook);
    let run = |c: char| (c as u32).checked_sub(RUNS).map(|i| runs[i as usize].0);
    if count(&ps) <= MOST || c.len() == 1 {
        let text: String = c.iter().map(|&c| run(c).map_or(c.to_string(), str::to_owned)).collect();
        if ps.chars().any(|c| !space(c)) {
            // (a run of phonemes alone may be longer: at its spaces)
            let mut rest: Vec<char> = ps.chars().collect();
            while rest.len() > MOST {
                let at = rest[..=MOST].iter().rposition(|&c| c == ' ').filter(|&i| i > 0).unwrap_or(MOST);
                out.push(Piece { text: strip(&text).to_owned(), phonemes: strip(&rest[..at].iter().collect::<String>()).to_owned(), words: Vec::new() });
                rest.drain(..at);
            }
            out.push(Piece { text: strip(&text).to_owned(), phonemes: strip(&rest.iter().collect::<String>()).to_owned(), words: Vec::new() });
        }
        return;
    }
    // in two, at the best mark near the middle
    // (not inside of 8.22 or 10:30)
    let ends = |i: usize, marks: &str| marks.contains(c[i - 1]) && !marks.contains(c[i]) && !(c[i - 1].is_ascii() && c[i].is_ascii_alphanumeric());
    let best = |marks: &str| (1..c.len()).filter(|&i| ends(i, marks)).min_by_key(|&i| (2 * i).abs_diff(c.len()));
    let at = best("。！？.!?…").or_else(|| best("；;：:")).or_else(|| best("，、,—”」』）)")).or_else(|| (1..c.len()).filter(|&i| space(c[i - 1])).min_by_key(|&i| (2 * i).abs_diff(c.len()))).unwrap_or(c.len() / 2);
    fitted(&c[..at], runs, lang, hook, out);
    fitted(&c[at..], runs, lang, hook, out);
}

fn said(c: &[char], runs: &[(&str, String)], lang: Lang, hook: Option<Hook>) -> String {
    let is_run = |c: char| c as u32 >= RUNS;
    let mut out = String::new();
    for part in c.chunk_by(|a, b| !is_run(*a) && !is_run(*b)) {
        let ps = if is_run(part[0]) {
            runs[(part[0] as u32 - RUNS) as usize].1.clone()
        } else {
            let text: String = part.iter().collect();
            match lang {
                Lang::Chinese => chinese::old(&text),
                Lang::Chinese11 => chinese::new(&text, |w| phonemes_of(&english::words(w, Lang::American, hook))),
                Lang::Japanese => japanese::say(&text),
                Lang::Spanish | Lang::Italian | Lang::Portuguese | Lang::French | Lang::Hindi => spelled(&text, lang),
                Lang::American | Lang::British => String::new(),
            }
        };
        if !out.is_empty() && !ps.is_empty() && !ps.starts_with(|c| ";:,.!?…)”".contains(c)) && !out.ends_with(['(', '“']) {
            out.push(' ');
        }
        out += &ps;
    }
    out
}

/// A text of a language that is read by its spelling: words, numbers and marks in their order.
fn spelled(text: &str, lang: Lang) -> String {
    let letter = |c: char| if lang == Lang::Hindi { hindi::is_letter(c) } else { c.is_alphabetic() };
    let c: Vec<char> = text.to_lowercase().chars().map(|c| if c == '’' { '\'' } else { c }).collect();
    let mut out = String::new();
    let mut i = 0;
    let mut gap = false;
    // the word before in this phrase
    let mut before = String::new();
    while i < c.len() {
        let mut j = i;
        if letter(c[i]) {
            while j < c.len() && letter(c[j]) {
                j += 1;
            }
            let w: String = c[i..j].iter().collect();
            // (l'opera, dell'anno: one word with what follows)
            let tied = lang != Lang::Hindi && c.get(j) == Some(&'\'') && c.get(j + 1).is_some_and(|c| c.is_alphabetic());
            if gap && !out.is_empty() && !out.ends_with(['(', '“', ' ']) {
                out.push(' ');
            }
            out += &match lang {
                Lang::Hindi => hindi::word(&w),
                Lang::French => {
                    let from = j + c[j..].iter().take_while(|&&x| space(x) || x == '-').count();
                    let after: String = if tied { String::new() } else { c[from..].iter().take_while(|&&x| letter(x)).collect() };
                    french::word(&latin::letters(&w, lang), &before, &after)
                }
                // (c'è)
                Lang::Italian if tied && w == "c" => "ʧ".to_owned(),
                _ => latin::word(&w, lang),
            };
            gap = !tied;
            before = w;
            i = j + tied as usize;
        } else if let Some(d) = c[i].to_digit(10).or_else(|| hindi::digit(c[i])) {
            let mut n = u64::from(d);
            j += 1;
            // (12.000 and 12 000 as well as 12000; more digits than anybody says one by one)
            while let Some(d) = c.get(j).and_then(|x| x.to_digit(10).or_else(|| hindi::digit(*x))) {
                n = n.saturating_mul(10).saturating_add(u64::from(d));
                j += 1;
            }
            while c.get(j).is_some_and(|x| ".\u{a0}\u{202f}".contains(*x) || lang == Lang::Hindi && *x == ',') && c[j + 1..].iter().take_while(|x| x.is_ascii_digit()).count() == 3 && n < 1_000_000 {
                n = n * 1000 + c[j + 1..j + 4].iter().fold(0, |s, x| s * 10 + u64::from(x.to_digit(10).unwrap_or(0)));
                j += 4;
            }
            let words = if n >= 1_000_000_000 { c[i..j].iter().filter_map(|x| x.to_digit(10)).map(|d| number(u64::from(d), lang)).collect::<Vec<_>>().join(" ") } else { number(n, lang) };
            for w in words.split(' ') {
                if !out.is_empty() && !out.ends_with(['(', '“', ' ']) {
                    out.push(' ');
                }
                out += &match lang {
                    Lang::Hindi => hindi::word(w),
                    Lang::French => french::word(w, "", ""),
                    _ => latin::word(w, lang),
                };
            }
            before.clear();
            gap = true;
            i = j;
        } else {
            let mark = match c[i] {
                '«' | '„' => '“',
                '»' => '”',
                '–' => '—',
                '।' | '॥' => '.',
                m => m,
            };
            if SIGNS.contains(mark) && mark != ' ' {
                if "(“—".contains(mark) && !out.is_empty() && !out.ends_with(' ') {
                    out.push(' ');
                }
                out.push(mark);
                before.clear();
                gap = !"(“".contains(mark);
            } else if space(mark) || mark == '-' {
                gap = true;
            }
            i += 1;
        }
    }
    out
}

fn number(n: u64, lang: Lang) -> String {
    match lang {
        Lang::Hindi => hindi::number(n),
        Lang::French => french::number(n),
        _ => latin::number(n, lang),
    }
}

// ------------------------------------------------------------------ English pieces: kokoro/pipeline.py

fn count(s: &str) -> usize {
    s.chars().count()
}

fn phonemes_of(words: &[Word]) -> String {
    let all: String = words.iter().flat_map(|w| [w.phonemes.as_str(), if w.space { " " } else { "" }]).collect();
    strip(&all).to_owned()
}

fn piece(words: &[Word]) -> Piece {
    let text: String = words.iter().flat_map(|w| [w.text.as_str(), if w.space { " " } else { "" }]).collect();
    Piece { text: strip(&text).to_owned(), phonemes: phonemes_of(words), words: words.to_vec() }
}

/// Where to cut words that are too long with the next one: behind the last full stop, else colon, else comma, so that the rest fits.
fn last_stop(words: &[Word], with_next: usize) -> usize {
    for stops in ["!.?…", ":;", ",—"] {
        let is_stop = |w: &Word| !w.phonemes.is_empty() && count(&w.phonemes) == 1 && stops.contains(w.phonemes.as_str());
        let Some(mut z) = words.iter().rposition(is_stop) else { continue };
        z += 1;
        if words.get(z).is_some_and(|w| w.phonemes == ")" || w.phonemes == "”") {
            z += 1;
        }
        if with_next - count(&phonemes_of(&words[..z])) <= MOST {
            return z;
        }
    }
    words.len()
}

fn cut(words: Vec<Word>, out: &mut Vec<Piece>) {
    let mut put = |words: &[Word]| {
        let mut p = piece(words);
        if count(&p.phonemes) > MOST {
            p.phonemes = p.phonemes.chars().take(MOST).collect();
        }
        if !p.phonemes.is_empty() {
            out.push(p);
        }
    };
    let mut now: Vec<Word> = Vec::new();
    let mut length = 0;
    for w in words {
        let n = count(&w.phonemes);
        // (spaces at the end of the phonemes do not count, nor the one behind the word)
        let with = length + count(w.phonemes.trim_end_matches(space));
        let mut own = n + w.space as usize;
        if with > MOST {
            let rest = now.split_off(last_stop(&now, with));
            put(&now);
            now = rest;
            length = count(&phonemes_of(&now));
            if now.is_empty() && n == 0 {
                own = 0;
            }
        }
        length += own;
        now.push(w);
    }
    if !now.is_empty() {
        put(&now);
    }
}

/// The words of a Chinese text, as jieba cuts them (for others than Kokoro: Chatterbox).
pub fn chinese_words(text: &str) -> Vec<String> {
    chinese::words(text)
}
