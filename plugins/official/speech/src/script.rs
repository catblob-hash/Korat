//! A text to say as its lines: who says each, how, and the pauses between them. The same for every speech model (speech.rs).
//!
//!   Alice: Did you hear that?            a line begins with a voice's name and a colon (`：` too), or the name in brackets: `[Alice] ...`, `[Speaker_1]: ...`
//!   Bob (whispering): Hear what?         how it is said, behind the name in round brackets; in square ones behind a `|`: `[Bob|whispering]`
//!   [pause 1.5]                          silence of so many seconds: `[pause:1.5s]`, `[pause=500ms]`, `[停顿 2]`, SSML's `<break time="500ms"/>`
//!
//! Only names that were given count: "Note: this" is a text like any other. A voice without a name is called by its number: `Speaker 1:`, `[S1]`, `说话人1：`. A line without a
//! name goes on with the voice before it; lines of one voice are one text, as they stood.

/// A voice's lines, or silence.
#[derive(Clone, Debug, PartialEq)]
pub enum Part {
    /// which voice (None: nobody was named yet), how it speaks here ("": as ever), what
    Say { who: Option<usize>, how: String, text: String },
    /// seconds
    Rest(f64),
}

/// Longest silence a mark can ask for.
const MOST_REST: f64 = 60.0;

fn folded(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace() && *c != '_' && *c != '-').flat_map(char::to_lowercase).collect()
}

/// Which voice a name is.
fn who(name: &str, names: &[String]) -> Option<usize> {
    let n = folded(name);
    if n.is_empty() {
        return None;
    }
    if let Some(k) = names.iter().position(|v| folded(v) == n) {
        return Some(k);
    }
    // (by number: only voices that have no name of their own)
    let word = ["speaker", "spk", "说话人", "角色", "s", ""].iter().find_map(|w| n.strip_prefix(w))?;
    let k = word.parse::<usize>().ok().filter(|k| (1..=names.len()).contains(k))? - 1;
    names[k].trim().is_empty().then_some(k)
}

/// The name a line begins with: the voice, how it speaks, what is left of the line.
fn named<'t>(line: &'t str, names: &[String]) -> Option<(usize, &'t str, &'t str)> {
    let s = line.trim_start();
    let colon = |s: &'t str| s.trim_start().strip_prefix([':', '：']);
    if let Some(inside) = s.strip_prefix('[') {
        let end = inside.find(']')?;
        let (name, how) = inside[..end].split_once('|').unwrap_or((&inside[..end], ""));
        // (instruction: as other programs write it)
        let how = how.trim();
        let how = how.strip_prefix("instruction:").or_else(|| how.strip_prefix("instruct:")).unwrap_or(how);
        let rest = &inside[end + 1..];
        return Some((who(name, names)?, how.trim(), colon(rest).unwrap_or(rest).trim_start()));
    }
    let at = s.find([':', '：'])?;
    let head = &s[..at];
    let rest = colon(&s[at..])?.trim_start();
    if let Some(open) = head.find(['(', '（']) {
        let how = head[open..].trim_end().strip_suffix([')', '）'])?;
        let how = how.trim_start_matches(['(', '（']);
        return Some((who(&head[..open], names)?, how.trim(), rest));
    }
    Some((who(head, names)?, "", rest))
}

/// A mark of silence at the beginning of `s`: its length in bytes, seconds.
fn rest(s: &str) -> Option<(usize, f64)> {
    let time = |t: &str| -> Option<f64> {
        let t = t.trim().trim_matches(['"', '\'']).trim().to_lowercase();
        let (n, by) = if let Some(n) = t.strip_suffix("ms") { (n, 0.001) } else { (t.strip_suffix("s").or_else(|| t.strip_suffix("秒")).unwrap_or(&t), 1.0) };
        n.trim().parse::<f64>().ok().map(|v| v * by).filter(|v| (0.0..=MOST_REST).contains(v))
    };
    if let Some(inside) = s.strip_prefix('[') {
        let end = inside.find(']')?;
        let t = inside[..end].trim();
        let word = ["pause", "停顿", "静音", "silence", "break"].iter().find_map(|w| t.get(..w.len()).filter(|h| h.eq_ignore_ascii_case(w)).map(|_| &t[w.len()..]))?;
        let t = word.trim_start().trim_start_matches([':', '=', '：']).trim();
        // ([pause]: a short one)
        return Some((end + 2, if t.is_empty() { 0.5 } else { time(t)? }));
    }
    let tag = s.strip_prefix("<break")?;
    let end = tag.find('>')?;
    let t = tag[..end].trim_end_matches('/').trim();
    if t.is_empty() {
        return Some((6 + end + 1, 0.5));
    }
    let v = if let Some(v) = t.strip_prefix("time") {
        time(v.trim_start().strip_prefix('=')?)?
    } else {
        let v = t.strip_prefix("strength")?.trim_start().strip_prefix('=')?.trim().trim_matches(['"', '\'']);
        match v {
            "none" => 0.0,
            "x-weak" => 0.1,
            "weak" => 0.25,
            "medium" => 0.5,
            "strong" => 1.0,
            "x-strong" => 2.0,
            _ => return None,
        }
    };
    Some((6 + end + 1, v))
}

/// The parts of a text. Without marks and names: one, the text as it is.
pub fn parts(text: &str, names: &[String]) -> Vec<Part> {
    let mut out: Vec<Part> = Vec::new();
    let mut last: Option<(usize, String)> = None;
    let push = |now: &mut Option<(Option<usize>, String, Vec<&str>)>, out: &mut Vec<Part>| {
        if let Some((who, how, lines)) = now.take() {
            let text = lines.join("\n");
            if !text.trim().is_empty() {
                out.push(Part::Say { who, how, text });
            }
        }
    };
    // (the text between two silences)
    let mut lines = |s: &str, out: &mut Vec<Part>| {
        if names.is_empty() {
            if !s.trim().is_empty() {
                out.push(Part::Say { who: None, how: String::new(), text: s.to_owned() });
            }
            return;
        }
        let mut now: Option<(Option<usize>, String, Vec<&str>)> = None;
        for l in s.split('\n') {
            match named(l, names) {
                Some((k, how, rest)) => {
                    // (one voice's lines one after the other are one text, unless how it speaks changes)
                    let same = now.as_ref().is_some_and(|n| n.0 == Some(k) && n.1 == how);
                    if !same {
                        push(&mut now, out);
                        now = Some((Some(k), how.to_owned(), Vec::new()));
                    }
                    last = Some((k, how.to_owned()));
                    now.as_mut().expect("just put").2.push(rest);
                }
                None => {
                    let (k, how) = last.clone().map_or((None, String::new()), |(k, h)| (Some(k), h));
                    now.get_or_insert_with(|| (k, how, Vec::new())).2.push(l);
                }
            }
        }
        push(&mut now, out);
    };
    let (mut from, mut at) = (0, 0);
    while let Some(i) = text[at..].find(['[', '<']).map(|i| at + i) {
        match rest(&text[i..]) {
            Some((n, t)) => {
                lines(&text[from..i], &mut out);
                if t > 0.0 {
                    out.push(Part::Rest(t));
                }
                (from, at) = (i + n, i + n);
            }
            None => at = i + 1,
        }
    }
    lines(&text[from..], &mut out);
    out
}

/// Voices put together, as Kokoro's users write it: `vivian(2)+serena(1)`, `alice*0.3+bob*0.7`, `a+b` (alike). None: no such thing. The shares add up to 1.
pub fn mix(s: &str) -> Option<Vec<(String, f32)>> {
    if !s.contains('+') {
        return None;
    }
    let mut out = Vec::new();
    for p in s.split('+').map(str::trim) {
        let (name, share) = match (p.strip_suffix(')').and_then(|p| p.rsplit_once('(')), p.rsplit_once('*')) {
            (Some((n, w)), _) | (None, Some((n, w))) => (n.trim(), w.trim().parse::<f32>().ok()?),
            _ => (p, 1.0),
        };
        if name.is_empty() || !share.is_finite() || share < 0.0 {
            return None;
        }
        out.push((name.to_owned(), share));
    }
    let all: f32 = out.iter().map(|v| v.1).sum();
    (all > 0.0).then(|| out.into_iter().map(|(n, w)| (n, w / all)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn say(who: Option<usize>, how: &str, text: &str) -> Part {
        Part::Say { who, how: how.into(), text: text.into() }
    }

    #[test]
    fn a_plain_text_stays_as_it_is() {
        for t in ["Hello: world.\n [laughter] So.\n", " <b>x</b> [pauses] ", "Note: a [B EY1 S]"] {
            assert_eq!(parts(t, &[]), [say(None, "", t)]);
        }
        assert!(parts(" \n", &[]).is_empty());
    }

    #[test]
    fn silences() {
        assert_eq!(parts("One. [pause 1.5] Two.<break time=\"500ms\"/>Three.[PAUSE:2s]", &[]), [say(None, "", "One. "), Part::Rest(1.5), say(None, "", " Two."), Part::Rest(0.5), say(None, "", "Three."), Part::Rest(2.0)]);
        assert_eq!(parts("[停顿：1秒]好[pause]", &[]), [Part::Rest(1.0), say(None, "", "好"), Part::Rest(0.5)]);
        // (more than a minute is a mistake: it is read as it stands)
        assert_eq!(parts("a [pause 900] b", &[]), [say(None, "", "a [pause 900] b")]);
    }

    #[test]
    fn a_script() {
        let names = ["Alice".to_owned(), "Bob Lee".to_owned(), String::new()];
        let t = "It was dark.\nAlice: Did you hear that?\nI did.\nBob Lee (whispering): Hear what?\n[alice|loud] There!\nTime: 10:30\n[pause 1]\nSpeaker 3：Me too.\n[S3]: Really.\n\nbob_lee: No.";
        assert_eq!(
            parts(t, &names),
            [
                say(None, "", "It was dark."),
                say(Some(0), "", "Did you hear that?\nI did."),
                say(Some(1), "whispering", "Hear what?"),
                say(Some(0), "loud", "There!\nTime: 10:30\n"),
                Part::Rest(1.0),
                say(Some(2), "", "Me too.\nReally.\n"),
                say(Some(1), "", "No."),
            ]
        );
        // (behind a silence the same voice goes on; a voice with a name has no number)
        assert_eq!(parts("Alice: a [pause 1] b", &names), [say(Some(0), "", "a "), Part::Rest(1.0), say(Some(0), "", " b")]);
        assert_eq!(parts("Speaker 1: a", &names), [say(None, "", "Speaker 1: a")]);
        let two = [String::new(), String::new()];
        assert_eq!(parts("1: a\n说话人2：b\n[Speaker_1]: c\n3: d", &two), [say(Some(0), "", "a"), say(Some(1), "", "b"), say(Some(0), "", "c\n3: d")]);
        assert_eq!(parts("小明（小声）：好。", &["小明".to_owned()]), [say(Some(0), "小声", "好。")]);
    }

    #[test]
    fn voices_put_together() {
        assert_eq!(mix("vivian(3)+serena(1)"), Some(vec![("vivian".into(), 0.75), ("serena".into(), 0.25)]));
        assert_eq!(mix("a + b"), Some(vec![("a".into(), 0.5), ("b".into(), 0.5)]));
        assert_eq!(mix("a*0.5+b*1.5"), Some(vec![("a".into(), 0.25), ("b".into(), 0.75)]));
        assert!(mix("vivian").is_none() && mix("a+(2)").is_none() && mix("a(x)+b").is_none() && mix("a(0)+b(0)").is_none());
    }
}
