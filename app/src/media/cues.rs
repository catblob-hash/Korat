//! Subtitles out of a transcript whose service gives only times: its lines, or lines made of its words.

use serde_json::Value;

use super::catalog::Cue;
use super::template::{at, text};

/// A line of subtitles: from, to (seconds), what is said.
pub type Line = (f64, f64, String);

/// A line made of words is no longer than this (a wide letter counts as two), in time and in letters.
const MOST: (f64, usize) = (7.0, 64);
/// Silence that ends a line (seconds).
const PAUSE: f64 = 0.8;

/// What was found at a `cue`'s path, as lines.
pub fn lines(found: &[&Value], cue: &Cue) -> Vec<Line> {
    let num = |v: &Value, path: &str| at(v, path).first().and_then(|n| n.as_f64().or_else(|| n.as_str().and_then(|s| s.trim().trim_end_matches('s').parse().ok()))).map(|n| n / cue.per);
    let all = found.iter().filter_map(|v| {
        let from = num(v, &cue.start)?;
        let to = if cue.long.is_empty() { num(v, &cue.end)? } else { from + num(v, &cue.long)? };
        Some((from, to, text(at(v, &cue.text).first()?)))
    });
    if !cue.words {
        return all.map(|(a, b, t)| (a, b, t.trim().to_owned())).filter(|(.., t)| !t.is_empty()).collect();
    }
    let mut out: Vec<Line> = Vec::new();
    for (a, b, word) in all.filter(|(.., w)| !w.is_empty()) {
        let new = out.last().is_none_or(|(from, to, line)| {
            let over = wide(line) + wide(&word) > MOST.1 || b - from > MOST.0 || a - to > PAUSE;
            // (a sentence ends a line; what is only a mark stays with its word)
            !mark(&word) && (over || line.trim_end().ends_with(['.', '?', '!', '。', '？', '！', '…']))
        });
        if new {
            out.push((a, b, word.trim_start().to_owned()));
            continue;
        }
        let (_, to, line) = out.last_mut().unwrap();
        // (some services give words bare, others with the space before them; Chinese and Japanese have none)
        let glued = cue.spaced || word.starts_with(char::is_whitespace) || line.ends_with(char::is_whitespace) || mark(&word) || line.chars().last().is_some_and(cjk) || word.chars().next().is_some_and(cjk);
        if !glued {
            line.push(' ');
        }
        line.push_str(&word);
        *to = b.max(*to);
    }
    out.into_iter().map(|(a, b, t)| (a, b, t.trim().to_owned())).filter(|(.., t)| !t.is_empty()).collect()
}

/// Lines as a .srt file.
pub fn srt(lines: &[Line]) -> String {
    let when = |s: f64| {
        let ms = (s.max(0.0) * 1000.0).round() as u64;
        format!("{:02}:{:02}:{:02},{:03}", ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, ms % 1000)
    };
    lines.iter().enumerate().map(|(i, (a, b, t))| format!("{}\n{} --> {}\n{t}\n\n", i + 1, when(*a), when(*b))).collect()
}

fn cjk(c: char) -> bool {
    matches!(c, '\u{3000}'..='\u{30ff}' | '\u{3400}'..='\u{9fff}' | '\u{f900}'..='\u{faff}' | '\u{ff00}'..='\u{ff60}')
}

fn wide(s: &str) -> usize {
    s.chars().map(|c| if cjk(c) { 2 } else { 1 }).sum()
}

fn mark(s: &str) -> bool {
    !s.trim().is_empty() && s.trim().chars().all(|c| c.is_ascii_punctuation() || matches!(c, '，' | '。' | '？' | '！' | '、' | '；' | '：' | '…' | '”' | '）' | '」'))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn cue(words: bool, per: f64) -> Cue {
        serde_json::from_value(json!({"text": "w", "start": "a", "end": "b", "per": per, "words": words})).unwrap()
    }

    #[test]
    fn lines_as_they_come() {
        let v = json!([{"w": " Hello there. ", "a": 0, "b": 1500}, {"w": "", "a": 1500, "b": 1600}, {"w": "Bye", "a": 3_725_040, "b": 3_726_000}]);
        let l = lines(&v.as_array().unwrap().iter().collect::<Vec<_>>(), &cue(false, 1000.0));
        assert_eq!(srt(&l), "1\n00:00:00,000 --> 00:00:01,500\nHello there.\n\n2\n01:02:05,040 --> 01:02:06,000\nBye\n\n");
    }

    #[test]
    fn lines_made_of_words() {
        let words = |w: &[(&str, f64, f64)]| -> Vec<Line> {
            let v: Vec<Value> = w.iter().map(|(w, a, b)| json!({"w": w, "a": a, "b": b})).collect();
            lines(&v.iter().collect::<Vec<_>>(), &cue(true, 1.0))
        };
        // (a sentence, then a pause)
        let l = words(&[("Hello", 0.0, 0.4), ("there", 0.4, 0.8), (".", 0.8, 0.8), ("How", 0.9, 1.0), ("are you", 1.0, 1.4), ("fine", 3.0, 3.4)]);
        assert_eq!(l, [(0.0, 0.8, "Hello there.".to_owned()), (0.9, 1.4, "How are you".to_owned()), (3.0, 3.4, "fine".to_owned())]);
        // (spaces that come with the words, and none between Chinese ones)
        assert_eq!(words(&[("And", 0.0, 0.1), (" so", 0.1, 0.2), (" on", 0.2, 0.3)])[0].2, "And so on");
        assert_eq!(words(&[("你", 0.0, 0.1), ("好", 0.1, 0.2), ("，", 0.2, 0.2), ("世界", 0.3, 0.5)])[0].2, "你好，世界");
        // (never longer than a line)
        let many: Vec<(&str, f64, f64)> = (0..40).map(|i| ("word", f64::from(i) * 0.1, f64::from(i) * 0.1 + 0.1)).collect();
        assert!(words(&many).len() > 2 && words(&many).iter().all(|l| l.2.len() <= MOST.1));
    }
}
