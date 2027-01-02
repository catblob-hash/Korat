//! Classes of characters, as Python and its regular expressions have them.

use super::table::numbers;
use std::sync::LazyLock;
use unicode_categories::UnicodeCategories;

/// \p{L}, and what str.isalpha is made of.
pub fn letter(c: char) -> bool {
    c.is_ascii_alphabetic() || (!c.is_ascii() && c.is_letter())
}

/// \p{Lu}
pub fn upper(c: char) -> bool {
    c.is_ascii_uppercase() || (!c.is_ascii() && c.is_letter_uppercase())
}

/// \p{Ll}
pub fn lower(c: char) -> bool {
    c.is_ascii_lowercase() || (!c.is_ascii() && c.is_letter_lowercase())
}

/// str.isspace, \s
pub fn space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// The digit a character is, in whatever script: \d.
pub fn digit(c: char) -> Option<u32> {
    if c.is_ascii() {
        return c.to_digit(10);
    }
    let z = &RULES.zeros;
    let i = z.partition_point(|&z| z <= c as u32);
    let d = c as u32 - z[i.checked_sub(1)?];
    (d < 10).then_some(d)
}

pub fn strip(s: &str) -> &str {
    s.trim_matches(space)
}

/// No capital in it, and none but capitals: `s == s.lower()`, `s == s.upper()`.
pub fn is_low(s: &str) -> bool {
    if s.is_ascii() { !s.bytes().any(|b| b.is_ascii_uppercase()) } else { s.to_lowercase() == s }
}

pub fn is_up(s: &str) -> bool {
    if s.is_ascii() { !s.bytes().any(|b| b.is_ascii_lowercase()) } else { s.to_uppercase() == s }
}

/// Sorted ranges of code points.
pub struct Class(Vec<u32>);

impl Class {
    pub fn has(&self, c: char) -> bool {
        // (first and last of each range in turn: inside one, an odd number of them begin before c, or c is a first or a last one)
        let n = self.0.partition_point(|&x| x < c as u32);
        n % 2 == 1 || self.0.get(n) == Some(&(c as u32))
    }
}

/// spaCy's lists: what a word is cut by, and its classes of letters.
pub struct Rules {
    pub exceptions: Vec<Vec<String>>,
    pub alpha: Class,
    pub alpha_lower: Class,
    pub alpha_upper: Class,
    pub icons: Class,
    zeros: Vec<u32>,
}

pub static RULES: LazyLock<Rules> = LazyLock::new(|| {
    let [words, alpha, lower, upper, icons, zeros]: [Vec<u8>; 6] = super::table::unpack(include_bytes!("data/rules.bin")).try_into().expect("six columns");
    let words = String::from_utf8(words).expect("text");
    let class = |b: Vec<u8>| Class(numbers(&b));
    Rules {
        exceptions: words.lines().map(|l| l.split('\t').map(str::to_owned).collect()).collect(),
        alpha: class(alpha),
        alpha_lower: class(lower),
        alpha_upper: class(upper),
        icons: class(icons),
        zeros: numbers(&zeros),
    }
});
