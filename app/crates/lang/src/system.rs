//! The languages the system's user reads.

use std::sync::OnceLock;

use crate::Lang;

/// The language of the system: the first of the user's that the app has, else English.
pub fn system() -> Lang {
    static SYS: OnceLock<Lang> = OnceLock::new();
    *SYS.get_or_init(|| locales().iter().find_map(|l| Lang::of(l)).unwrap_or(Lang::EN))
}

/// The locale the user has first (`zh-Hans-CN`; "" when not known).
pub fn locale() -> &'static str {
    locales().first().map_or("", String::as_str)
}

/// The user's locales, the preferred ones first. Asked once: they change under a running app only when someone means to
/// log out for it.
fn locales() -> &'static [String] {
    static ALL: OnceLock<Vec<String>> = OnceLock::new();
    ALL.get_or_init(ask)
}

#[cfg(target_os = "macos")]
fn ask() -> Vec<String> {
    let out = std::process::Command::new("defaults").args(["read", "-g", "AppleLanguages"]).output().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
    let v = listed(&out);
    if v.is_empty() { from_environment() } else { v }
}

/// What `defaults` prints of a list: `(`, then a line each, quoted where it is not a plain word, then `)`.
#[cfg(any(target_os = "macos", test))]
fn listed(out: &str) -> Vec<String> {
    out.lines().map(|l| l.trim().trim_matches(|c| matches!(c, '"' | ',' | '(' | ')')).to_owned()).filter(|l| !l.is_empty()).collect()
}

#[cfg(windows)]
fn ask() -> Vec<String> {
    // (the display languages, not the regional format: that is how dates and numbers are written)
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetUserPreferredUILanguages(flags: u32, count: *mut u32, names: *mut u16, len: *mut u32) -> i32;
    }
    const MUI_LANGUAGE_NAME: u32 = 8;
    let (mut n, mut len) = (0u32, 0u32);
    // SAFETY: a null buffer asks for the size, in UTF-16 units.
    if unsafe { GetUserPreferredUILanguages(MUI_LANGUAGE_NAME, &mut n, std::ptr::null_mut(), &mut len) } == 0 || len == 0 {
        return Vec::new();
    }
    let mut buf = vec![0u16; len as usize];
    // SAFETY: the buffer holds the `len` units asked for; the names come NUL-separated, two NULs at the end.
    if unsafe { GetUserPreferredUILanguages(MUI_LANGUAGE_NAME, &mut n, buf.as_mut_ptr(), &mut len) } == 0 {
        return Vec::new();
    }
    buf.split(|&c| c == 0).filter(|w| !w.is_empty()).map(String::from_utf16_lossy).collect()
}

#[cfg(any(target_family = "wasm", all(unix, not(target_os = "macos"))))]
fn ask() -> Vec<String> {
    from_environment()
}

#[cfg(any(unix, target_family = "wasm"))]
fn from_environment() -> Vec<String> {
    // (LANGUAGE is a list of its own, `de:fr`)
    ["LANGUAGE", "LC_ALL", "LC_MESSAGES", "LANG"].iter().filter_map(|k| std::env::var(k).ok()).flat_map(|v| v.split(':').map(str::to_owned).collect::<Vec<_>>()).filter(|v| !v.is_empty() && v != "C" && v != "POSIX").collect()
}

/// A locale as languages are told apart by: `zh_CN.UTF-8` is `zh-cn`, Chinese goes by how it is written (`zh-Hans-CN` is
/// `zh`, `zh-TW` is `zh-hant`), and the tongues written as Chinese are as it is.
pub(crate) fn plain(locale: &str) -> String {
    let l = locale.trim().split(['.', '@']).next().unwrap_or_default().replace('_', "-").to_ascii_lowercase();
    let mut parts = l.split('-');
    let tongue = parts.next().unwrap_or_default();
    let more: Vec<&str> = parts.collect();
    match tongue {
        "zh" | "cmn" | "yue" | "wuu" | "hak" | "nan" | "gan" | "hsn" | "cdo" | "cjy" | "cpx" | "czh" | "czo" | "lzh" | "ltc" | "mnp" | "och" => {
            let traditional = more.contains(&"hant") || !more.contains(&"hans") && more.iter().any(|p| matches!(*p, "tw" | "hk" | "mo"));
            if traditional { "zh-hant".to_owned() } else { "zh".to_owned() }
        }
        _ => l,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locales_are_read_as_they_are_written() {
        assert_eq!(listed("(\n    \"zh-Hans-CN\",\n    en,\n    \"ja-JP\"\n)\n"), ["zh-Hans-CN", "en", "ja-JP"]);
        let all = [("zh-Hans-CN", "zh"), ("zh_CN.UTF-8", "zh"), ("zh-TW", "zh-hant"), ("zh-Hant-HK", "zh-hant"), ("zh-Hans-HK", "zh"), ("yue-HK", "zh-hant"), ("pt_BR@x", "pt-br"), ("en", "en")];
        for (locale, to) in all {
            assert_eq!(plain(locale), to, "{locale}");
        }
    }
}
