//! Numbers in English words, as misaki has them from a library: cardinals ("one thousand, two hundred and thirty-four"), ordinals,
//! years, decimals. Numbers are strings of digits here, of any length.

const SMALL: [&str; 20] = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
];
const TENS: [&str; 10] = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];
const GROUPS: [&str; 22] = [
    "",
    " thousand",
    " million",
    " billion",
    " trillion",
    " quadrillion",
    " quintillion",
    " sextillion",
    " septillion",
    " octillion",
    " nonillion",
    " decillion",
    " undecillion",
    " duodecillion",
    " tredecillion",
    " quattuordecillion",
    " quindecillion",
    " sexdecillion",
    " septendecillion",
    " octodecillion",
    " novemdecillion",
    " vigintillion",
];

fn trimmed(digits: &str) -> &str {
    digits.trim_start_matches('0')
}

fn digit(b: u8) -> &'static str {
    SMALL[(b - b'0') as usize]
}

/// Each digit for itself.
pub fn spelled(digits: &str) -> String {
    digits.bytes().map(digit).collect::<Vec<_>>().join(" ")
}

fn group(n: usize) -> String {
    match n {
        0..20 => SMALL[n].to_owned(),
        20..100 if n.is_multiple_of(10) => TENS[n / 10].to_owned(),
        20..100 => format!("{}-{}", TENS[n / 10], SMALL[n % 10]),
        _ if n.is_multiple_of(100) => format!("{} hundred", SMALL[n / 100]),
        _ => format!("{} hundred and {}", SMALL[n / 100], group(n % 100)),
    }
}

pub fn cardinal(digits: &str) -> String {
    let d = trimmed(digits);
    if d.is_empty() {
        return SMALL[0].to_owned();
    }
    let count = d.len().div_ceil(3);
    if count > GROUPS.len() {
        return spelled(d); // (no name for so many)
    }
    let mut out = String::new();
    let mut from = 0;
    for i in (0..count).rev() {
        let to = d.len() - 3 * i;
        let n: usize = d[from..to].parse().expect("digits");
        from = to;
        if n == 0 {
            continue;
        }
        if !out.is_empty() {
            out += if i == 0 && n < 100 { " and " } else { ", " };
        }
        out += &group(n);
        out += GROUPS[i];
    }
    out
}

pub fn ordinal(digits: &str) -> String {
    let all = cardinal(digits);
    let cut = all.rfind([' ', '-']).map_or(0, |i| i + 1);
    let (head, last) = all.split_at(cut);
    let last = match last {
        "one" => "first".to_owned(),
        "two" => "second".to_owned(),
        "three" => "third".to_owned(),
        "five" => "fifth".to_owned(),
        "eight" => "eighth".to_owned(),
        "nine" => "ninth".to_owned(),
        "twelve" => "twelfth".to_owned(),
        w => match w.strip_suffix('y') {
            Some(w) => format!("{w}ieth"),
            None => format!("{w}th"),
        },
    };
    format!("{head}{last}")
}

/// Four digits as a year, said in two halves ("nineteen ninety"). Where the first half would be nothing or round and the second under ten, as any number.
pub fn year(digits: &str) -> String {
    let n: usize = digits.parse().expect("digits");
    let (first, second) = (n / 100, n % 100);
    if first == 0 || (first.is_multiple_of(10) && second < 10) {
        return cardinal(digits);
    }
    let second = match second {
        0 => "hundred".to_owned(),
        1..10 => format!("oh-{}", SMALL[second]),
        _ => group(second),
    };
    format!("{} {second}", group(first))
}

/// digits . digits, as the number they are: 3.10 is "three point one", 3. "three point zero".
pub fn decimal(number: &str) -> String {
    let x: f64 = number.parse().unwrap_or(0.0);
    let s = format!("{x}");
    let (whole, rest) = s.split_once('.').unwrap_or((&s, "0"));
    format!("{} point {}", cardinal(whole), spelled(rest))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_of_numbers() {
        let c = [("0", "zero"), ("007", "seven"), ("21", "twenty-one"), ("100", "one hundred"), ("342", "three hundred and forty-two"), ("1001", "one thousand and one"), ("1042", "one thousand and forty-two"),
            ("1234567", "one million, two hundred and thirty-four thousand, five hundred and sixty-seven"), ("2000000", "two million"), ("1000100", "one million, one hundred")];
        c.iter().for_each(|(d, w)| assert_eq!(cardinal(d), *w));
        let o = [("1", "first"), ("12", "twelfth"), ("20", "twentieth"), ("42", "forty-second"), ("100", "one hundredth"), ("101", "one hundred and first"), ("1000", "one thousandth")];
        o.iter().for_each(|(d, w)| assert_eq!(ordinal(d), *w));
        let y = [("1990", "nineteen ninety"), ("5555", "fifty-five fifty-five"), ("2017", "twenty seventeen"), ("1066", "ten sixty-six"), ("3000", "three thousand"), ("2001", "two thousand and one"),
            ("1901", "nineteen oh-one"), ("1900", "nineteen hundred"), ("2000", "two thousand"), ("2010", "twenty ten"), ("0123", "one twenty-three")];
        y.iter().for_each(|(d, w)| assert_eq!(year(d), *w));
        let d = [("3.14", "three point one four"), ("0.50", "zero point five"), ("3.", "three point zero"), ("0.00001", "zero point zero zero zero zero one"), ("1234.5", "one thousand, two hundred and thirty-four point five")];
        d.iter().for_each(|(d, w)| assert_eq!(decimal(d), *w));
    }
}
