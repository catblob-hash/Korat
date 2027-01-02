//! How shortcuts are written in the interface. The code writes them as a Mac does (`⌘⇧S`); on another keyboard they read `Ctrl+Shift+S`.
//! One the program never hears of, because the browser it runs in keeps it, is not written at all.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

static MAC: AtomicBool = AtomicBool::new(cfg!(target_os = "macos"));
static ALL: AtomicBool = AtomicBool::new(true);
static KEPT: Mutex<&[&str]> = Mutex::new(&[]);

/// The keyboard is a Mac's, and which shortcuts are not the program's (`⌘W`).
pub fn set(mac: bool, kept: &'static [&'static str]) {
    MAC.store(mac, Relaxed);
    ALL.store(kept.is_empty(), Relaxed);
    *KEPT.lock().unwrap() = kept;
}

/// A text with its shortcuts as they are written here.
pub fn written(s: Arc<str>) -> Arc<str> {
    let (mac, all) = (MAC.load(Relaxed), ALL.load(Relaxed));
    if mac && all || !s.contains(is_sign) {
        return s;
    }
    write(&s, mac, *KEPT.lock().unwrap()).into()
}

fn is_sign(c: char) -> bool {
    matches!(c, '⌘' | '⌃' | '⌥' | '⇧' | '⌫' | '↵' | '↩')
}

fn write(s: &str, mac: bool, kept: &[&str]) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    let mut rest = s;
    while let Some(at) = rest.find(is_sign) {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let held = rest.find(|c| !matches!(c, '⌘' | '⌃' | '⌥' | '⇧')).unwrap_or(rest.len());
        let key = rest[held..].chars().next().filter(|c| is_sign(*c) || c.is_ascii_alphanumeric() || matches!(c, ',' | '.' | '/' | '[' | ']'));
        let end = held + key.map_or(0, char::len_utf8);
        let press = &rest[..end];
        rest = &rest[end..];
        if kept.contains(&press) {
            // (and what it stood in)
            for (open, close) in [("（", "）"), (" (", ")"), ("", "")] {
                if let (Some(before), Some(after)) = (out.strip_suffix(open).map(str::len), rest.strip_prefix(close)) {
                    out.truncate(before);
                    rest = after;
                    break;
                }
            }
            continue;
        }
        if mac {
            out.push_str(press);
            continue;
        }
        let mods = &press[..held];
        let mut parts: Vec<String> = [("Ctrl", ['⌘', '⌃']), ("Alt", ['⌥', '⌥']), ("Shift", ['⇧', '⇧'])].iter().filter(|(_, of)| mods.contains(of)).map(|(n, _)| (*n).to_owned()).collect();
        parts.extend(key.map(|k| match k {
            '⌫' => "Delete".to_owned(),
            '↵' | '↩' => "Enter".to_owned(),
            k => k.to_ascii_uppercase().to_string(),
        }));
        out.push_str(&parts.join("+"));
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::write;

    #[test]
    fn a_shortcut_reads_as_the_keyboard_has_it() {
        let pc = |s| write(s, false, &[]);
        assert_eq!([pc("⌘S"), pc("⇧⌘Z"), pc("⌥C"), pc("⌫"), pc("⌘↵"), pc("⌘0")], ["Ctrl+S", "Ctrl+Shift+Z", "Alt+C", "Delete", "Ctrl+Enter", "Ctrl+0"]);
        assert_eq!(pc("设置（⌘,）"), "设置（Ctrl+,）");
        assert_eq!(pc("滚轮缩放，⌃ 拖动框选"), "滚轮缩放，Ctrl 拖动框选");
        assert_eq!(pc("drag one in, or ⌘V"), "drag one in, or Ctrl+V");
    }

    #[test]
    fn what_the_browser_keeps_is_not_offered() {
        let web = |s, mac| write(s, mac, &["⌘W", "⌘T", "⌘⇧T"]);
        assert_eq!([web("关闭（⌘W）", true), web("Close (⌘W)", false), web("⌘⇧T", true), web("⌘W", false)], ["关闭", "Close", "", ""]);
        assert_eq!([web("保存（⌘S）", true), web("保存（⌘S）", false)], ["保存（⌘S）", "保存（Ctrl+S）"]);
    }
}
