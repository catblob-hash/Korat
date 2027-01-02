//! How a login with `ssh` is written, and the hosts of the user's own ssh configuration.

use std::path::PathBuf;

/// ssh's options that take a value (`-p 2222`, `-p2222`).
const VALUED: &str = "BbcDEeFIiJLlmOoPpQRSWw";

pub fn valued(word: &str) -> bool {
    word.strip_prefix('-').and_then(|flags| flags.chars().next()).is_some_and(|c| VALUED.contains(c))
}

/// An ssh command line as (host, key, the other options): `ssh -p 2222 -i ~/.ssh/box user@box` -> ("user@box",
/// "~/.ssh/box", "-p 2222"). A remote command after the host is dropped.
pub fn split_command(cmd: &str) -> (String, String, String) {
    let words: Vec<&str> = cmd.split_whitespace().collect();
    let mut i = usize::from(words.first().is_some_and(|w| *w == "ssh" || w.ends_with("/ssh")));
    let (mut host, mut key, mut rest) = (String::new(), String::new(), Vec::new());
    while i < words.len() {
        let w = words[i];
        i += 1;
        if let Some(flags) = w.strip_prefix('-').filter(|f| !f.is_empty()) {
            let c = flags.chars().next().unwrap_or(' ');
            if VALUED.contains(c) {
                let value = if flags.len() > 1 {
                    flags[c.len_utf8()..].to_owned()
                } else {
                    i += 1;
                    words.get(i - 1).map(|v| (*v).to_owned()).unwrap_or_default()
                };
                if c == 'i' && key.is_empty() {
                    key = value;
                } else if flags.len() > 1 {
                    rest.push(w.to_owned());
                } else {
                    rest.push(format!("{w} {value}").trim().to_owned());
                }
            } else {
                rest.push(w.to_owned());
            }
            continue;
        }
        if host.is_empty() {
            host = w.to_owned();
        } else {
            break;
        }
    }
    (host, key, rest.join(" "))
}

/// The hosts of ~/.ssh/config (no patterns), for picking one.
pub fn hosts() -> Vec<String> {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty());
    let home = if cfg!(windows) { var("USERPROFILE").or_else(|| var("HOME")) } else { var("HOME") };
    let text = std::fs::read_to_string(home.map(PathBuf::from).unwrap_or_default().join(".ssh/config")).unwrap_or_default();
    parse_hosts(&text)
}

pub fn parse_hosts(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for line in text.lines() {
        let l = line.trim();
        let mut words = l.split_whitespace();
        if !words.next().is_some_and(|w| w.eq_ignore_ascii_case("host")) {
            continue;
        }
        for h in words {
            if h.starts_with('#') {
                break;
            }
            if !h.contains(['*', '?', '!']) && !out.iter().any(|o| o == h) {
                out.push(h.to_owned());
            }
        }
    }
    out
}
