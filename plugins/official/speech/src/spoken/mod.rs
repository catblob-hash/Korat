//! A text as it is said: numbers, dates, times, money, units and signs written out in words, for speech models that read what stands there. The makers do it with
//! WeTextProcessing (VoxCPM's `normalize`, OmniVoice's `normalize_text`, both off by default), whose rules for Chinese and English (tn/{chinese,english}/rules, Apache-2.0)
//! this follows by hand; its own test texts are the measure (tests below). What stands in brackets of a model's marks ([laughter], {HH AH0 L OW1}, ZHE2) stays as it is.
//! Of other languages the whole numbers alone, as OmniVoice has it.
//!
//! Deliberately other than there: an English number of four digits is a year only from 1100 to 2099 and only where nothing is counted ("2345 apples" are not
//! "twenty three forty five"); 呃 and 啊, 儿 at a word's end and full-width signs stay; 万 and 亿 behind an amount of money stand in front of its currency.

mod chinese;
mod english;
mod others;
#[cfg(test)]
mod tests;

/// The digits a text has in any width, as ASCII.
fn half(c: char) -> char {
    match c {
        '０'..='９' => (b'0' + (c as u32 - '０' as u32) as u8) as char,
        c => c,
    }
}

pub(crate) fn chinese_letter(c: char) -> bool {
    ('\u{4e00}'..='\u{9fff}').contains(&c)
}

/// The two letters of a language by its code or English name; what is not told is read off the text: Chinese where it has Chinese letters, else English. (Japanese and
/// Korean are told by their own.)
fn language(told: &str, text: &str) -> String {
    let t = told.trim().to_lowercase();
    if !t.is_empty() && t != "auto" && t != "none" {
        let names = [("chinese", "zh"), ("english", "en"), ("german", "de"), ("french", "fr"), ("spanish", "es"), ("italian", "it"), ("portuguese", "pt"), ("russian", "ru"), ("japanese", "ja"), ("korean", "ko"), ("cantonese", "zh")];
        let t = names.iter().find(|n| n.0 == t).map_or(t.as_str(), |n| n.1);
        return t.split(['-', '_']).next().unwrap_or(t).to_owned();
    }
    let any = |f: fn(char) -> bool| text.chars().any(f);
    if any(|c| ('\u{3040}'..='\u{30ff}').contains(&c)) {
        "ja"
    } else if any(|c| ('\u{ac00}'..='\u{d7af}').contains(&c)) {
        "ko"
    } else if any(chinese_letter) {
        "zh"
    } else if any(|c| ('\u{0400}'..='\u{04ff}').contains(&c)) {
        "ru"
    } else {
        "en"
    }
    .to_owned()
}

/// The end of a mark that begins at `at`: brackets with no other inside, capitals with a tone behind them (`pinyin`).
fn mark(c: &[char], at: usize, pinyin: bool) -> Option<usize> {
    let close = match c[at] {
        '[' => ']',
        '{' => '}',
        'A'..='Z' if pinyin => {
            let n = c[at..].iter().take_while(|c| c.is_ascii_uppercase()).count();
            // (O2O is none)
            let tone = c.get(at + n).is_some_and(|d| ('1'..='5').contains(d)) && !c.get(at + n + 1).is_some_and(char::is_ascii_alphanumeric);
            return tone.then_some(at + n + 1);
        }
        _ => return None,
    };
    let n = c[at + 1..].iter().position(|x| *x == close || *x == c[at])?;
    (c[at + 1 + n] == close).then_some(at + n + 2)
}

/// `text` with its numbers and signs in words. `told`: its language, or "".
pub fn written_out(text: &str, told: &str) -> String {
    let lang = language(told, text);
    let c: Vec<char> = plain(text).chars().map(half).collect();
    let say = |s: &[char], before: Option<char>, after: Option<char>| -> String {
        match lang.as_str() {
            "zh" => chinese::said(s, before),
            "en" => english::said(s, before, after),
            l => others::said(s, l),
        }
    };
    let mut out = String::new();
    let (mut from, mut at) = (0, 0);
    while at < c.len() {
        // (a tone's capitals begin a run of letters)
        let own = at == 0 || !c[at - 1].is_ascii_alphanumeric();
        match mark(&c, at, lang == "zh" && own || at > 0 && chinese_letter(c[at - 1])) {
            Some(end) => {
                out += &say(&c[from..at], from.checked_sub(1).map(|i| c[i]), Some(c[at]));
                out.extend(&c[at..end]);
                (from, at) = (end, end);
            }
            None => at += 1,
        }
    }
    out += &say(&c[from..], from.checked_sub(1).map(|i| c[i]), None);
    out
}

/// A text without Markdown and pictures of faces, as VoxCPM's `clean_text`: code gone, links as their words, headings and lists as lines.
fn plain(text: &str) -> String {
    use onig::Regex;
    use std::sync::LazyLock;
    static RULES: LazyLock<Vec<(Regex, &str)>> = LazyLock::new(|| {
        [
            (r"(?m)```.*?```", ""),
            (r"`[^`\n]*`", ""),
            (r"!\[[^\]\n]*\]\([^)\n]+\)", ""),
            (r"\[([^\]\n]+)\]\([^)\n]+\)", "\u{1}"),
            (r"(?<![^\n])[ \t]*[-*+][ \t]+(?=\S)", ""),
            (r"(?<![^\n])#{1,6}[ \t]*", ""),
            (r"\*\*([^*\n]+)\*\*", "\u{1}"),
            (r"</?[A-Za-z][^<>\n]*>", ""),
            ("[\u{1F000}-\u{1FAFF}\u{2600}-\u{27BF}\u{2B00}-\u{2BFF}]\u{FE0F}?|\u{200D}|\u{FE0F}", ""),
        ]
        .into_iter()
        .map(|(r, t)| (Regex::new(r).expect("a rule of ours"), t))
        .collect()
    });
    let mut s = text.to_owned();
    for (r, to) in RULES.iter() {
        s = r.replace_all(&s, |c: &onig::Captures<'_>| if *to == "\u{1}" { c.at(1).unwrap_or("").to_owned() } else { (*to).to_owned() });
    }
    s
}

/// Digits at the beginning (with commas between groups of three where `grouped`): how many characters, the digits.
fn digits(c: &[char], grouped: bool) -> (usize, String) {
    let n = c.iter().take_while(|c| c.is_ascii_digit()).count();
    if grouped && (1..=3).contains(&n) {
        let mut end = n;
        while c.get(end) == Some(&',') && c.len() >= end + 4 && c[end + 1..end + 4].iter().all(char::is_ascii_digit) && !c.get(end + 4).is_some_and(char::is_ascii_digit) {
            end += 4;
        }
        if end > n {
            return (end, c[..end].iter().filter(|c| **c != ',').collect());
        }
    }
    (n, c[..n].iter().collect())
}

/// `.` and digits: how many characters (0: none), the digits.
fn behind_point(c: &[char]) -> (usize, String) {
    if c.first() != Some(&'.') {
        return (0, String::new());
    }
    let (n, d) = digits(&c[1..], false);
    if n == 0 { (0, d) } else { (n + 1, d) }
}

fn starts(c: &[char], s: &str) -> bool {
    let mut n = 0;
    s.chars().all(|x| {
        n += 1;
        c.get(n - 1) == Some(&x)
    })
}

fn blanks(c: &[char]) -> usize {
    c.iter().take_while(|c| **c == ' ').count()
}

/// The longest entry of a table that stands at the beginning: its length, what it is called.
fn longest<'t>(c: &[char], table: &'t [(&'t str, &'t str)]) -> Option<(usize, &'t str)> {
    table.iter().filter(|(s, _)| starts(c, s)).map(|(s, t)| (s.chars().count(), *t)).max_by_key(|m| m.0)
}
