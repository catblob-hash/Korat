//! The options an instance's backend starts with, as its details panel shows them: a control for each, and the command line they
//! make together, either of which sets the other. What the backend takes, and how it reads it, is in its `args.rs`; an
//! option there that has no control here is typed into the line, which keeps whatever it does not know.

use crate::conn::words;

/// What an option takes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Takes {
    /// Nothing: it is there or it is not.
    Nothing,
    /// A value; what the backend has without it.
    Value(&'static str),
    /// A value it can do without: on by itself, with what it then has.
    Maybe(&'static str),
    /// One of these (the option's value, its name); the first is what the backend has without it.
    One(&'static [(&'static str, &'static str)]),
}

pub struct Opt {
    pub flag: &'static str,
    pub name: &'static str,
    pub takes: Takes,
    /// The embedded client implements this option too.
    pub plain: bool,
}

const fn opt(flag: &'static str, name: &'static str, takes: Takes, plain: bool) -> Opt {
    Opt { flag, name, takes, plain }
}

/// The options with a control, in their groups (as ComfyUI has them where it has the same).
pub const GROUPS: [(&str, &[Opt]); 6] = [
    (
        "网络",
        &[
            opt("--listen", "开放推理 API", Takes::Maybe("0.0.0.0:8000"), false),
            opt("--enable-cors-header", "允许跨域", Takes::Maybe("*"), false),
            opt("--port", "端口", Takes::Value("自动"), false),
            opt("--max-upload-size", "最大上传（MB）", Takes::Value("512"), false),
        ],
    ),
    ("显卡", &[opt("--default-device", "显卡编号", Takes::Value("0"), false)]),
    ("缓存", &[opt("--cache-lru", "保留最近几次运行", Takes::Value("4"), false), opt("--cache-none", "不保留", Takes::Nothing, false)]),
    ("预览", &[opt("--preview-method", "采样预览", Takes::One(&[("auto", "自动"), ("none", "关闭")]), false)]),
    (
        "功能",
        &[
            opt("--disable-metadata", "不写入元数据", Takes::Nothing, true),
            opt("--disable-api-nodes", "停用 API 节点", Takes::Nothing, true),
            opt("--disable-plugins", "停用插件", Takes::Nothing, true),
            opt("--plugins-directory", "插件位置", Takes::Value(""), true),
        ],
    ),
    ("日志", &[opt("--verbose", "日志级别", Takes::One(&[("info", "info"), ("error", "error"), ("warn", "warn"), ("debug", "debug"), ("trace", "trace")]), false), opt("--log-stdout", "写到标准输出", Takes::Nothing, false)]),
];

/// The options in a line's words: where each begins, and how many words it is. A value is what comes next, unless that
/// is an option itself.
fn found(all: &[String], o: &Opt) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for (i, w) in all.iter().enumerate() {
        if w == o.flag {
            let value = o.takes != Takes::Nothing && all.get(i + 1).is_some_and(|v| !v.starts_with("--"));
            out.push((i, 1 + usize::from(value)));
        } else if w.strip_prefix(o.flag).is_some_and(|rest| rest.starts_with('=')) {
            out.push((i, 1));
        }
    }
    out
}

/// What a line gives an option (the last time it does): None, it is not there; empty, it is there by itself.
pub fn value(line: &str, o: &Opt) -> Option<String> {
    let all = words(line);
    let (at, n) = found(&all, o).pop()?;
    Some(match all[at].split_once('=') {
        Some((_, v)) => v.to_owned(),
        None if n == 2 => all[at + 1].clone(),
        None => String::new(),
    })
}

/// The line with the option given `value` (None: without it), where it was or else at the end; the rest is as it was.
pub fn with(line: &str, o: &Opt, value: Option<&str>) -> String {
    let mut all = words(line);
    let was = found(&all, o);
    let at = was.first().map_or(all.len(), |w| w.0);
    for (at, n) in was.into_iter().rev() {
        all.drain(at..at + n);
    }
    if let Some(v) = value {
        let new = [Some(o.flag.to_owned()), Some(v.to_owned()).filter(|v| !v.trim().is_empty())];
        all.splice(at..at, new.into_iter().flatten());
    }
    line_of(&all)
}

/// Words as a command line that is read back as them.
fn line_of(all: &[String]) -> String {
    let word = |w: &String| {
        let plain = !w.is_empty() && !w.chars().any(|c| c.is_whitespace() || c == '"' || c == '\'');
        if plain {
            w.clone()
        } else if w.contains('\'') {
            format!("\"{}\"", w.replace('"', ""))
        } else {
            format!("'{w}'")
        }
    };
    all.iter().map(word).collect::<Vec<_>>().join(" ")
}

/// A line's options one by one, each with its values, to be shown.
pub fn each(line: &str) -> Vec<String> {
    let mut out: Vec<Vec<String>> = Vec::new();
    for w in words(line) {
        match out.last_mut() {
            Some(last) if !w.starts_with("--") => last.push(w),
            _ => out.push(vec![w]),
        }
    }
    out.iter().map(|o| line_of(o)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(flag: &str) -> &'static Opt {
        GROUPS.iter().flat_map(|g| g.1).find(|o| o.flag == flag).unwrap()
    }

    #[test]
    fn a_line_and_its_controls_say_the_same() {
        let line = "--listen --cache-lru 9 --unknown x --preview-method=none --disable-metadata";
        assert_eq!(value(line, of("--listen")).as_deref(), Some(""));
        assert_eq!(value(line, of("--cache-lru")).as_deref(), Some("9"));
        assert_eq!(value(line, of("--preview-method")).as_deref(), Some("none"));
        assert_eq!(value(line, of("--disable-metadata")).as_deref(), Some(""));
        assert_eq!(value(line, of("--port")), None);
        // (set where it is, taken away, added at the end; what is not known stays)
        let l = with(line, of("--listen"), Some("0.0.0.0:9000"));
        assert_eq!(l, "--listen 0.0.0.0:9000 --cache-lru 9 --unknown x --preview-method=none --disable-metadata");
        let l = with(&with(&l, of("--cache-lru"), None), of("--preview-method"), None);
        assert_eq!(l, "--listen 0.0.0.0:9000 --unknown x --disable-metadata");
        assert_eq!(with(&l, of("--port"), Some("8200")), "--listen 0.0.0.0:9000 --unknown x --disable-metadata --port 8200");
        // (given twice, the last one counts, and one is left)
        let twice = "--port 1 --log-stdout --port 2";
        assert_eq!(value(twice, of("--port")).as_deref(), Some("2"));
        assert_eq!(with(twice, of("--port"), Some("3")), "--port 3 --log-stdout");
        assert_eq!(with(twice, of("--port"), None), "--log-stdout");
    }

    #[test]
    fn words_with_spaces_stay_whole() {
        let l = with("", of("--plugins-directory"), Some("/my plugins/it's"));
        assert_eq!(l, "--plugins-directory \"/my plugins/it's\"");
        assert_eq!(value(&l, of("--plugins-directory")).as_deref(), Some("/my plugins/it's"));
        assert_eq!(with(&l, of("--disable-metadata"), Some("")), "--plugins-directory \"/my plugins/it's\" --disable-metadata");
        assert_eq!(each("--port 1 --models-directory '/a b' --log-stdout"), ["--port 1", "--models-directory '/a b'", "--log-stdout"]);
        assert!(each("  ").is_empty());
    }
}
