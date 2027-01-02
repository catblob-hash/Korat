//! What the planners of ACE's songs were trained to read a song's description in: PyYAML's dump of a flat mapping (yaml.dump(.., allow_unicode=True), its emitter's rules
//! for plain and quoted scalars and where a line longer than 80 is broken). After PyYAML 6 (Kirill Simonov, MIT). Values of one line only.

use std::sync::LazyLock;

const WIDTH: usize = 80;

/// Texts that would be read back as something else (YAML 1.1): numbers, dates, yes and no, nothing.
fn other(s: &str) -> bool {
    static NOT_TEXT: LazyLock<onig::Regex> = LazyLock::new(|| {
        let all = [
            r"yes|Yes|YES|no|No|NO|true|True|TRUE|false|False|FALSE|on|On|ON|off|Off|OFF",
            r"[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+][0-9]+)?|\.[0-9][0-9_]*(?:[eE][-+][0-9]+)?|[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\.[0-9_]*|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN)",
            r"[-+]?0b[0-1_]+|[-+]?0[0-7_]+|[-+]?(?:0|[1-9][0-9_]*)|[-+]?0x[0-9a-fA-F_]+|[-+]?[1-9][0-9_]*(?::[0-5]?[0-9])+",
            r"<<|~|null|Null|NULL||=",
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}|[0-9]{4}-[0-9][0-9]?-[0-9][0-9]?(?:[Tt]|[ \t]+)[0-9][0-9]?:[0-9]{2}:[0-9]{2}(?:\.[0-9]*)?(?:[ \t]*(?:Z|[-+][0-9][0-9]?(?::[0-9]{2})?))?",
        ];
        onig::Regex::new(&format!(r"\A(?:{})\z", all.join("|"))).unwrap()
    });
    NOT_TEXT.is_match(s)
}

/// Whether a text can stand as it is, and whether in single quotes.
fn styles(c: &[char]) -> (bool, bool) {
    if c.is_empty() {
        return (true, true);
    }
    let blank = |i: usize| c.get(i).is_none_or(|c| "\0 \t\r\n\u{85}\u{2028}\u{2029}".contains(*c));
    let starts = |s: &str| c.iter().take(3).collect::<String>() == s;
    let mut marks = starts("---") || starts("...");
    let (mut odd, mut breaks) = (false, false);
    for (i, ch) in c.iter().enumerate() {
        marks |= if i == 0 { "#,[]{}&*!|>'\"%@`".contains(*ch) || ("?:-".contains(*ch) && blank(1)) } else { (*ch == ':' && blank(i + 1)) || (*ch == '#' && blank(i - 1)) };
        breaks |= matches!(ch, '\u{85}' | '\u{2028}' | '\u{2029}');
        odd |= !matches!(ch, '\n' | ' '..='~' | '\u{85}' | '\u{a0}'..='\u{d7ff}' | '\u{e000}'..='\u{fffd}' | '\u{10000}'..='\u{10fffe}') || *ch == '\u{feff}';
    }
    let ends = c[0] == ' ' || c[c.len() - 1] == ' ';
    (!(marks || odd || ends || breaks), !odd)
}

/// A mapping's value behind its key, `at` letters into the line.
pub fn scalar(s: &str, mut at: usize) -> String {
    let c: Vec<char> = s.chars().collect();
    let (as_is, single) = styles(&c);
    let mut out = String::from(" ");
    at += 1;
    if (as_is && !other(s)) || single {
        let quoted = !(as_is && !other(s));
        if quoted {
            out.push('\'');
            at += 1;
        }
        // words and runs of spaces in turn; a single space beyond the width becomes a line break
        let mut i = 0;
        while i < c.len() {
            let space = c[i] == ' ';
            let n = c[i..].iter().take_while(|x| (**x == ' ') == space).count();
            if space && n == 1 && at > WIDTH && i > 0 && i + n < c.len() {
                out.push_str("\n  ");
                at = 2;
            } else {
                for x in &c[i..i + n] {
                    out.push(*x);
                    at += 1;
                    if quoted && *x == '\'' {
                        out.push('\'');
                        at += 1;
                    }
                }
            }
            i += n;
        }
        if quoted {
            out.push('\'');
        }
        return out;
    }
    // double quotes: what cannot be shown is written by its number
    out.push('"');
    at += 1;
    let (mut a, mut b) = (0, 0);
    while b <= c.len() {
        let ch = c.get(b).copied();
        if ch.is_none_or(|x| matches!(x, '"' | '\\' | '\u{85}' | '\u{2028}' | '\u{2029}' | '\u{feff}') || !matches!(x, ' '..='~' | '\u{a0}'..='\u{d7ff}' | '\u{e000}'..='\u{fffd}')) {
            if a < b {
                out.extend(&c[a..b]);
                at += b - a;
                a = b;
            }
            if let Some(x) = ch {
                let word = match x {
                    '\0' => "\\0".into(),
                    '\u{7}' => "\\a".into(),
                    '\u{8}' => "\\b".into(),
                    '\t' => "\\t".into(),
                    '\n' => "\\n".into(),
                    '\u{b}' => "\\v".into(),
                    '\u{c}' => "\\f".into(),
                    '\r' => "\\r".into(),
                    '\u{1b}' => "\\e".into(),
                    '"' => "\\\"".into(),
                    '\\' => "\\\\".into(),
                    '\u{85}' => "\\N".into(),
                    '\u{a0}' => "\\_".into(),
                    '\u{2028}' => "\\L".into(),
                    '\u{2029}' => "\\P".into(),
                    x if (x as u32) < 0x100 => format!("\\x{:02X}", x as u32),
                    x if (x as u32) < 0x10000 => format!("\\u{:04X}", x as u32),
                    x => format!("\\U{:08X}", x as u32),
                };
                at += word.chars().count();
                out.push_str(&word);
                a = b + 1;
            }
        }
        if b > 0 && b + 1 < c.len() && (ch == Some(' ') || a >= b) && at + b.saturating_sub(a) > WIDTH + a.saturating_sub(b) {
            if a < b {
                out.extend(&c[a..b]);
                a = b;
            }
            out.push_str("\\\n  ");
            at = 2;
            if c[a] == ' ' {
                out.push('\\');
                at += 1;
            }
        }
        b += 1;
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn as_pyyaml_writes_them() {
        for (s, want) in [
            ("G major", " G major"),
            ("no", " 'no'"),
            ("en", " en"),
            ("C# minor", " C# minor"),
            ("it's: a test", " 'it''s: a test'"),
            ("- item", " '- item'"),
            ("a: b", " 'a: b'"),
            ("12:30", " '12:30'"),
            ("a\tb", " \"a\\tb\""),
            ("", " ''"),
        ] {
            assert_eq!(scalar(s, 8), want, "{s:?}");
        }
        let long = "An emotional ballad with a slow piano and strings that swell towards the end, sung by a woman in a low voice.";
        assert_eq!(scalar(long, 8), " An emotional ballad with a slow piano and strings that swell towards the\n  end, sung by a woman in a low voice.");
    }
}
