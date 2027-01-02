//! Which form of a word goes with a number, by language: the forms are written in this order in its file (as Unicode's CLDR
//! has them, for whole numbers and the ones with a part behind the point).

/// The place of `number`'s form in a list like `{n|hour|hours}`.
pub fn form(code: &str, number: &str) -> usize {
    let plain: String = number.chars().filter(|c| !matches!(c, ',' | ' ' | '\u{a0}' | '\u{202f}')).collect();
    let n: f64 = plain.trim_start_matches('-').parse().unwrap_or(0.0);
    let whole = !plain.contains('.');
    let (n10, n100) = (n as u64 % 10, n as u64 % 100);
    let tongue = code.split('-').next().unwrap_or(code);
    match tongue {
        // no forms at all
        "zh" | "ja" | "ko" | "vi" | "th" | "id" | "ms" | "lo" | "km" | "my" => 0,
        // one: 0 and 1, and what lies between
        "fr" | "hi" | "bn" | "fa" | "gu" => usize::from(n >= 2.0),
        "pt" if code != "pt-PT" => usize::from(n >= 2.0),
        // one (1, 21), few (2-4, 22-24), many (0, 5-20, 25)
        "ru" | "uk" | "be" | "sr" | "hr" | "bs" => match (n10, n100) {
            _ if !whole => 1,
            (1, x) if x != 11 => 0,
            (2..=4, x) if !(12..=14).contains(&x) => 1,
            _ => 2,
        },
        "pl" => match (n10, n100) {
            _ if whole && n == 1.0 => 0,
            (2..=4, x) if whole && !(12..=14).contains(&x) => 1,
            _ => 2,
        },
        // one, few (2-4), many
        "cs" | "sk" => match n as u64 {
            _ if !whole => 2,
            1 => 0,
            2..=4 => 1,
            _ => 2,
        },
        // zero, one, two, few (3-10), many (11-99), other
        "ar" => match n as u64 {
            _ if !whole => 5,
            x @ 0..=2 => x as usize,
            _ if (3..=10).contains(&n100) => 3,
            _ if n100 >= 11 => 4,
            _ => 5,
        },
        // one, other
        _ => usize::from(!(whole && n == 1.0)),
    }
}

#[cfg(test)]
mod tests {
    use super::form;

    #[test]
    fn numbers_take_their_language_s_form() {
        let all = |code: &str, ns: &[&str]| ns.iter().map(|n| form(code, n)).collect::<Vec<_>>();
        assert_eq!(all("en", &["0", "1", "2", "1.0", "21", "1,001"]), [1, 0, 1, 1, 1, 1]);
        assert_eq!(all("zh", &["0", "1", "2"]), [0, 0, 0]);
        assert_eq!(all("fr", &["0", "1", "1.5", "2"]), [0, 0, 0, 1]);
        assert_eq!(all("ru", &["1", "2", "5", "11", "12", "21", "22", "111", "0"]), [0, 1, 2, 2, 2, 0, 1, 2, 2]);
        assert_eq!(all("pl", &["1", "2", "5", "21", "22", "12"]), [0, 1, 2, 2, 1, 2]);
        assert_eq!(all("cs", &["1", "3", "5", "1.5"]), [0, 1, 2, 2]);
        assert_eq!(all("ar", &["0", "1", "2", "3", "11", "100", "103"]), [0, 1, 2, 3, 4, 5, 3]);
        assert_eq!(all("pt-BR", &["0", "2"]), [0, 1]);
        assert_eq!(all("pt-PT", &["0", "1", "2"]), [1, 0, 1]);
    }
}
