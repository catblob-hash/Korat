//! What Korat's shared text rules ask of the crate `onig` (a C library, which a plugin cannot have), over `fancy-regex`.

pub struct Regex { inside: fancy_regex::Regex, whole: fancy_regex::Regex }
pub struct Captures<'t>(fancy_regex::Captures<'t>);
impl Captures<'_> {
    pub fn at(&self, n: usize) -> Option<&str> { self.0.get(n).map(|m| m.as_str()) }
}
impl Regex {
    #[allow(clippy::result_large_err)]
    pub fn new(p: &str) -> Result<Regex, fancy_regex::Error> { Ok(Regex { inside: fancy_regex::Regex::new(p)?, whole: fancy_regex::Regex::new(&format!(r"\A(?:{p})\z"))? }) }
    /// Whether all of a text is what the expression says, as onig means it.
    pub fn is_match(&self, s: &str) -> bool { self.whole.is_match(s).unwrap_or(false) }
    pub fn replace_all(&self, s: &str, mut to: impl FnMut(&Captures<'_>) -> String) -> String {
        let (mut out, mut from) = (String::with_capacity(s.len()), 0);
        for c in self.inside.captures_iter(s).map_while(|c| c.ok()) {
            let Some(m) = c.get(0) else { break };
            let (a, b) = (m.start(), m.end());
            out.push_str(&s[from..a]);
            out.push_str(&to(&Captures(c)));
            from = b;
        }
        out.push_str(&s[from..]);
        out
    }
}
