//! The texts of the source, for whoever makes a language of them: found by reading the code, so none is forgotten.
//! What a debug build's `--words` writes and the tests check with (`docs/translating.md`).

use std::collections::{HashMap, HashSet};
use std::path::Path;

use crate::table::{has_han, holes, of_source, wrong};
use crate::words::{Lines, OTHER};

/// A text in Chinese, where the source has it, with the English written next to it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Text {
    pub file: String,
    pub line: usize,
    pub zh: String,
    pub en: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
enum Token {
    Text(String),
    Word(String),
    Mark(char),
}

/// Rust as far as telling its string literals from everything else takes, with the line each is on.
fn tokens(s: &str) -> Vec<(Token, usize)> {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let (mut i, mut line) = (0, 1);
    let word = |c: u8| c.is_ascii_alphanumeric() || c == b'_' || c >= 0x80;
    while i < b.len() {
        let from = i;
        match b[i] {
            b'/' if b.get(i + 1) == Some(&b'/') => i = s[i..].find('\n').map_or(b.len(), |n| i + n),
            b'/' if b.get(i + 1) == Some(&b'*') => {
                let mut depth = 1;
                i += 2;
                while i < b.len() && depth > 0 {
                    match &b[i..(i + 2).min(b.len())] {
                        b"/*" => (depth, i) = (depth + 1, i + 2),
                        b"*/" => (depth, i) = (depth - 1, i + 2),
                        _ => i += 1,
                    }
                }
            }
            b'"' => {
                let start = i + 1;
                i = start;
                while i < b.len() && b[i] != b'"' {
                    i += if b[i] == b'\\' { 2 } else { 1 };
                }
                out.push((Token::Text(unescaped(&s[start..i.min(b.len())])), line));
                i += 1;
            }
            // (a character, not a lifetime)
            b'\'' => {
                let rest = &s[i + 1..];
                let end = if rest.starts_with('\\') { rest[2..].find('\'').map(|n| n + 2) } else { rest.char_indices().nth(1).filter(|(_, c)| *c == '\'').map(|(n, _)| n) };
                i += end.map_or(1, |n| n + 2);
            }
            c if word(c) => {
                while i < b.len() && word(b[i]) {
                    i += 1;
                }
                let w = &s[from..i];
                // (r"...", r#"..."#, and with a b or a c before)
                let hashes = b[i..].iter().take_while(|c| **c == b'#').count();
                if matches!(w, "r" | "br" | "cr") && b.get(i + hashes) == Some(&b'"') {
                    let start = i + hashes + 1;
                    let close = format!("\"{}", "#".repeat(hashes));
                    let end = s[start..].find(&close).map_or(b.len(), |n| start + n);
                    out.push((Token::Text(s[start..end].to_owned()), line));
                    i = (end + close.len()).min(b.len());
                } else if !(matches!(w, "b" | "c") && b.get(i) == Some(&b'"')) {
                    out.push((Token::Word(w.to_owned()), line));
                }
            }
            c if c.is_ascii_whitespace() => i += 1,
            c => {
                out.push((Token::Mark(c as char), line));
                i += 1;
            }
        }
        i = i.max(from + 1);
        line += b[from..i.min(b.len())].iter().filter(|c| **c == b'\n').count();
    }
    out
}

fn unescaped(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match it.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('r') => out.push('\r'),
            Some('0') => out.push('\0'),
            Some('u') => {
                let code: String = it.by_ref().skip(1).take_while(|c| *c != '}').collect();
                out.extend(u32::from_str_radix(&code, 16).ok().and_then(char::from_u32));
            }
            Some('x') => {
                let code: String = it.by_ref().take(2).collect();
                out.extend(u8::from_str_radix(&code, 16).ok().map(char::from));
            }
            // (a line broken in the source goes on without its indent)
            Some('\n') => while it.next_if(|c| c.is_whitespace()).is_some() {},
            Some(c) => out.push(c),
            None => {}
        }
    }
    out
}

/// The tokens without what only tests build: an item under `#[cfg(test)]`, to its closing brace or semicolon.
fn shipped(all: Vec<(Token, usize)>) -> Vec<(Token, usize)> {
    let is = |t: Option<&(Token, usize)>, w: &str| match t {
        Some((Token::Word(x), _)) => x == w,
        Some((Token::Mark(c), _)) => w.chars().eq([*c]),
        _ => false,
    };
    let mut out = Vec::with_capacity(all.len());
    let mut i = 0;
    while i < all.len() {
        if ["#", "[", "cfg", "(", "test", ")", "]"].iter().enumerate().all(|(k, w)| is(all.get(i + k), w)) {
            i += 7;
            let mut depth = 0i32;
            while let Some((t, _)) = all.get(i) {
                i += 1;
                match t {
                    Token::Mark('{' | '(' | '[') => depth += 1,
                    Token::Mark('}') if depth == 1 => break,
                    Token::Mark('}' | ')' | ']') => depth -= 1,
                    Token::Mark(';' | ',') if depth == 0 => break,
                    _ => {}
                }
            }
            continue;
        }
        out.push(all[i].clone());
        i += 1;
    }
    out
}

/// The Chinese texts of one file. The English is a literal right after the Chinese (`t("保存", "Save")`), or after the
/// name of its field (`zh: "保存", en: "Save"`).
pub fn texts_of(file: &str, source: &str) -> Vec<Text> {
    let all = shipped(tokens(source));
    let mut out = Vec::new();
    for (i, (t, line)) in all.iter().enumerate() {
        let Token::Text(zh) = t else { continue };
        let en = matches!(all.get(i + 1), Some((Token::Mark(','), _)))
            .then(|| match (all.get(i + 2), all.get(i + 3), all.get(i + 4)) {
                (Some((Token::Text(en), _)), ..) | (Some((Token::Word(_), _)), Some((Token::Mark(':'), _)), Some((Token::Text(en), _))) => Some(en),
                _ => None,
            })
            .flatten()
            .filter(|en| !has_han(en));
        // (its punctuation alone is a text where it has its English: `t("；", "; ")`)
        if !(zh.chars().any(|c| ('\u{3400}'..='\u{9fff}').contains(&c)) || en.is_some() && of_source(zh)) {
            continue;
        }
        out.push(Text { file: file.to_owned(), line: *line, zh: zh.clone(), en: en.cloned() });
    }
    out
}

/// The Chinese texts under a folder of the source, tests left out, in the order of its files.
pub fn texts(dir: &Path) -> Vec<Text> {
    let mut out = Vec::new();
    let mut found: Vec<_> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|f| f.path()).collect();
    found.sort();
    for p in found {
        let name = p.file_name().unwrap_or_default().to_string_lossy().into_owned();
        if p.is_dir() {
            if !matches!(name.as_str(), "tests" | "examples" | "target") {
                out.extend(texts(&p));
            }
        } else if name.ends_with(".rs")
            && !name.trim_end_matches(".rs").ends_with("tests")
            && let Ok(s) = std::fs::read_to_string(&p)
        {
            out.extend(texts_of(&p.to_string_lossy(), &s));
        }
    }
    out
}

/// The lines of a language's file for texts with their English, the first meaning of a text plain and any other under its
/// English.
pub fn keyed(texts: impl IntoIterator<Item = (String, String)>) -> Vec<(String, String)> {
    let mut plain: HashMap<String, String> = HashMap::new();
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for (zh, en) in texts {
        let key = match plain.get(&zh) {
            Some(first) if *first == en => continue,
            Some(_) => format!("{zh}{OTHER}{en}"),
            None => {
                plain.insert(zh.clone(), en.clone());
                zh
            }
        };
        if seen.insert(key.clone()) {
            out.push((key, en));
        }
    }
    out
}

/// A language's file with every text in `all` (its key and its English): the translations it has are kept, a text without
/// one gets its English behind a `=`, and what the source has no more is left out. Answers it, and how many are missing.
pub fn updated(old: &str, all: &[(String, String)]) -> Result<(String, usize), String> {
    let Lines(old) = serde_json::from_str(old).map_err(|e| e.to_string())?;
    let had: HashMap<&str, &str> = old.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    let mut lines: Vec<(&str, String)> = old.iter().filter(|(k, _)| k.starts_with('@')).map(|(k, v)| (k.as_str(), v.clone())).collect();
    let mut missing = 0;
    for (k, en) in all {
        let word = had.get(k.as_str()).filter(|v| !v.is_empty() && !v.starts_with('='));
        missing += usize::from(word.is_none());
        lines.push((k, word.map_or_else(|| format!("={en}"), |v| (*v).to_owned())));
    }
    Ok((written(&lines), missing))
}

/// A file as it is kept: a text and its translation to a line.
pub fn written(lines: &[(&str, String)]) -> String {
    let line = |(k, v): &(&str, String)| format!("  {}: {}", serde_json::Value::from(*k), serde_json::Value::from(v.as_str()));
    format!("{{\n{}\n}}\n", lines.iter().map(line).collect::<Vec<_>>().join(",\n"))
}

/// What is wrong with a language's file: placeholders that are not its texts'.
pub fn faults(l: crate::Lang) -> Vec<String> {
    let w = l.words();
    w.pairs(true).chain(w.pairs(false)).filter_map(|(k, v)| wrong(k, v).map(|e| format!("{}: {k:?} -> {v:?}: {e}", l.code()))).collect()
}

/// A source text as it can come out: something in place of each placeholder.
pub fn sample(zh: &str) -> String {
    let mut out = String::new();
    let mut at = 0;
    for (a, b) in holes(zh) {
        out += &zh[at..a];
        out += "7";
        at = b;
    }
    out + &zh[at..]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_texts_of_a_source_file() {
        let source = r##"
            // t("注释", "a comment")
            const A: (&str, &str) = ("无标题", "Untitled");
            fn f<'a>(c: char) { t("保存\n", "Save"); if c == '"' { text("只有中文"); } /* "里面" */ }
            static B: Both = Both { zh: "两个\
                字段", en: r#"two "fields""# };
            #[cfg(test)]
            mod tests { fn g() { t("测试", "a test"); } }
            fn h() { say!(english, "名称无效：{name}", "Invalid name: {name}") }
        "##;
        let of: Vec<(usize, String, Option<String>)> = texts_of("a.rs", source).into_iter().map(|t| (t.line, t.zh, t.en)).collect();
        let both = |line, zh: &str, en: &str| (line, zh.to_owned(), Some(en.to_owned()));
        assert_eq!(of, [both(3, "无标题", "Untitled"), both(4, "保存\n", "Save"), (4, "只有中文".into(), None), both(5, "两个字段", "two \"fields\""), both(9, "名称无效：{name}", "Invalid name: {name}")]);
    }

    #[test]
    fn a_file_keeps_its_translations_and_names_what_is_missing() {
        let own = |v: &[(&str, &str)]| v.iter().map(|(a, b)| ((*a).to_owned(), (*b).to_owned())).collect::<Vec<_>>();
        let all = keyed(own(&[("删除", "Delete"), ("删除", "Remove"), ("删除", "Delete"), ("保存", "Save")]));
        assert_eq!(all, own(&[("删除", "Delete"), ("删除@@Remove", "Remove"), ("保存", "Save")]));
        let (file, missing) = updated(r#"{"@name": "Deutsch", "删除": "Löschen", "没了": "weg"}"#, &all).unwrap();
        assert_eq!(missing, 2);
        assert_eq!(file, "{\n  \"@name\": \"Deutsch\",\n  \"删除\": \"Löschen\",\n  \"删除@@Remove\": \"=Remove\",\n  \"保存\": \"=Save\"\n}\n");
        assert_eq!(sample("{} 个节点，{secs:.1} 秒"), "7 个节点，7 秒");
    }
}
