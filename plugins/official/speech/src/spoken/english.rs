//! English, after tn/english/rules of WeTextProcessing.

use super::{behind_point, blanks, digits, longest, starts};

const SMALL: [&str; 20] = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
];
const TENS: [&str; 10] = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];
const LARGE: [&str; 6] = ["", "thousand", "million", "billion", "trillion", "quadrillion"];
const MONTHS: [&str; 12] = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"];

/// (as it is written, one of it, many of it)
const UNITS: &[(&str, &str, &str)] = &[
    ("km²", "square kilometer", ""), ("km2", "square kilometer", ""), ("km/h", "kilometer per hour", "kilometers per hour"), ("km", "kilometer", ""), ("cm²", "square centimeter", ""), ("cm2", "square centimeter", ""),
    ("cm³", "cubic centimeter", ""), ("cm", "centimeter", ""), ("mm²", "square millimeter", ""), ("mm", "millimeter", ""), ("m²", "square meter", ""), ("m2", "square meter", ""), ("m³", "cubic meter", ""),
    ("m3", "cubic meter", ""), ("m/s", "meter per second", "meters per second"), ("μm", "micrometer", ""), ("nm", "nanometer", ""), ("mi²", "square mile", ""), ("sq mi", "square mile", ""), ("sq ft", "square foot", "square feet"),
    ("mi", "mile", ""), ("mph", "mile per hour", "miles per hour"), ("ft", "foot", "feet"), ("yd", "yard", ""), ("kg", "kilogram", ""), ("mg", "milligram", ""), ("μg", "microgram", ""), ("g", "gram", ""), ("lbs", "pound", ""),
    ("lb", "pound", ""), ("oz", "ounce", ""), ("ml", "milliliter", ""), ("mL", "milliliter", ""), ("L", "liter", ""), ("°C", "degree Celsius", "degrees Celsius"), ("°c", "degree Celsius", "degrees Celsius"),
    ("℃", "degree Celsius", "degrees Celsius"), ("°F", "degree Fahrenheit", "degrees Fahrenheit"), ("℉", "degree Fahrenheit", "degrees Fahrenheit"), ("°", "degree", ""), ("%", "percent", "percent"), ("GHz", "gigahertz", "gigahertz"),
    ("MHz", "megahertz", "megahertz"), ("kHz", "kilohertz", "kilohertz"), ("Hz", "hertz", "hertz"), ("GB", "gigabyte", ""), ("MB", "megabyte", ""), ("KB", "kilobyte", ""), ("TB", "terabyte", ""), ("kbps", "kilobit per second", "kilobits per second"),
    ("Mbps", "megabit per second", "megabits per second"), ("kWh", "kilowatt hour", ""), ("kW", "kilowatt", ""), ("MW", "megawatt", ""), ("W", "watt", ""), ("V", "volt", ""), ("ms", "millisecond", ""), ("ns", "nanosecond", ""), ("s", "second", ""),
    ("min", "minute", ""), ("hrs", "hour", ""), ("hr", "hour", ""), ("h", "hour", ""), ("dB", "decibel", ""), ("kcal", "kilocalorie", ""), ("rpm", "revolution per minute", "revolutions per minute"), ("Pa", "pascal", ""),
];
/// (sign, one, many, the hundredth part, many of them)
const MONEY: &[(&str, &str, &str, &str, &str)] = &[
    ("US$", "us dollar", "us dollars", "cent", "cents"), ("HK$", "hong kong dollar", "hong kong dollars", "cent", "cents"), ("A$", "australian dollar", "australian dollars", "cent", "cents"),
    ("C$", "canadian dollar", "canadian dollars", "cent", "cents"), ("$", "dollar", "dollars", "cent", "cents"), ("£", "pound", "pounds", "penny", "pence"), ("€", "euro", "euros", "cent", "cents"), ("¥", "yen", "yen", "", ""),
    ("￥", "yuan", "yuan", "", ""), ("₩", "won", "won", "", ""), ("₹", "rupee", "rupees", "", ""), ("฿", "baht", "baht", "", ""), ("₽", "ruble", "rubles", "", ""), ("USD", "us dollar", "us dollars", "cent", "cents"),
    ("EUR", "euro", "euros", "cent", "cents"), ("GBP", "pound", "pounds", "penny", "pence"), ("CNY", "yuan", "yuan", "", ""), ("JPY", "yen", "yen", "", ""),
];
/// Short forms that end with a point.
const SHORT: &[(&str, &str)] = &[
    ("Mr.", "Mister"), ("Mrs.", "Misses"), ("Ms.", "Miss"), ("Dr.", "Doctor"), ("Prof.", "Professor"), ("Hon.", "Honorable"), ("Mt.", "Mount"), ("Maj.", "Major"), ("Rev.", "Reverend"), ("Gov.", "governor"), ("Sgt.", "Sergeant"),
    ("Capt.", "Captain"), ("Gen.", "General"), ("Lt.", "Lieutenant"), ("Bldg.", "Building"), ("Apt.", "Apartment"), ("Vol.", "Volume"), ("vs.", "versus"), ("etc.", "et cetera"), ("e.g.", "for example"), ("i.e.", "that is"),
    ("approx.", "approximately"), ("Ph.D.", "PHD"), ("Jr.", "Junior"), ("Sr.", "Senior"), ("Inc.", "Incorporated"), ("Ltd.", "Limited"), ("Corp.", "Corporation"), ("Co.", "company"), ("Dept.", "Department"), ("Mon.", "Monday"),
    ("Tue.", "Tuesday"), ("Wed.", "Wednesday"), ("Thu.", "Thursday"), ("Fri.", "Friday"), ("Sat.", "Saturday"), ("Sun.", "Sunday"),
];

fn each(d: &str) -> String {
    d.bytes().map(|b| SMALL[(b - b'0') as usize]).collect::<Vec<_>>().join(" ")
}
/// ... behind a point, where 0 is oh.
fn tail(d: &str) -> String {
    each(d).replace("zero", "oh")
}

fn hundreds(n: u32, last: bool) -> String {
    let mut w: Vec<String> = Vec::new();
    if n >= 100 {
        w.push(format!("{} hundred", SMALL[(n / 100) as usize]));
    }
    let r = n % 100;
    if r > 0 {
        let s = if r < 20 { SMALL[r as usize].to_owned() } else if r % 10 == 0 { TENS[(r / 10) as usize].to_owned() } else { format!("{} {}", TENS[(r / 10) as usize], SMALL[(r % 10) as usize]) };
        w.push(if last && n >= 100 { format!("and {s}") } else { s });
    }
    w.join(" ")
}

/// A whole number ("one hundred and one"); one of more than eighteen digits, or with a 0 in front, digit by digit.
pub(super) fn cardinal(d: &str) -> String {
    if d.len() > 18 || (d.len() > 1 && d.starts_with('0')) {
        return each(d);
    }
    let n: u64 = d.parse().unwrap_or(0);
    if n == 0 {
        return "zero".into();
    }
    let mut w = Vec::new();
    for i in (0..LARGE.len()).rev() {
        let v = (n / 1000u64.pow(i as u32) % 1000) as u32;
        if v == 0 {
            continue;
        }
        let s = hundreds(v, i == 0);
        w.push(match i {
            0 if v < 100 && !w.is_empty() => format!("and {s}"),
            0 => s,
            _ => format!("{s} {}", LARGE[i]),
        });
    }
    w.join(" ")
}

pub(super) fn ordinal(d: &str) -> String {
    let s = cardinal(d);
    let (head, last) = s.rsplit_once(' ').map_or(("", s.as_str()), |(a, b)| (a, b));
    let last = match last {
        "one" => "first".into(),
        "two" => "second".into(),
        "three" => "third".into(),
        "five" => "fifth".into(),
        "eight" => "eighth".into(),
        "nine" => "ninth".into(),
        "twelve" => "twelfth".into(),
        w if w.ends_with('y') => format!("{}ieth", &w[..w.len() - 1]),
        w => format!("{w}th"),
    };
    if head.is_empty() { last } else { format!("{head} {last}") }
}

fn below_hundred(d: &str) -> String {
    let n: u32 = d.parse().unwrap_or(0);
    if n < 10 { format!("oh {}", SMALL[n as usize]) } else { hundreds(n, false) }
}

/// 1988: nineteen eighty eight; 2005: two thousand and five; 1900: nineteen hundred.
pub(super) fn year(d: &str) -> String {
    let (a, b) = (&d[..2], &d[2..]);
    if a.ends_with('0') && b < "10" || a.ends_with('0') && a != "20" {
        return cardinal(d);
    }
    if b == "00" {
        return format!("{} hundred", cardinal(a));
    }
    format!("{} {}", cardinal(a), below_hundred(b))
}

fn is_year(d: &str) -> bool {
    d.len() == 4 && ("1100".."2100").contains(&d)
}

/// A number with a point: "three point one four".
fn decimal(whole: &str, part: &str) -> String {
    let w = if whole.is_empty() { String::new() } else { format!("{} ", cardinal(whole)) };
    if part.is_empty() { w.trim_end().to_owned() } else { format!("{w}point {}", tail(part)) }
}

struct Number {
    len: usize,
    whole: String,
    part: String,
    minus: bool,
}

fn number(c: &[char], signed: bool) -> Option<Number> {
    let minus = signed && matches!(c.first(), Some('-' | '−'));
    let from = minus as usize;
    let (n, whole) = digits(&c[from..], true);
    let (p, part) = behind_point(&c[from + n..]);
    if n + p == 0 {
        return None;
    }
    Some(Number { len: from + n + p, whole, part, minus })
}

impl Number {
    fn words(&self) -> String {
        format!("{}{}", if !self.minus { "" } else if self.part.is_empty() { "negative " } else { "minus " }, decimal(&self.whole, &self.part))
    }
    fn one(&self) -> bool {
        self.whole == "1" && self.part.is_empty()
    }
}

fn letter(c: Option<&char>) -> bool {
    c.is_some_and(|c| c.is_alphanumeric())
}

fn unit(c: &[char]) -> Option<(usize, &'static (&'static str, &'static str, &'static str))> {
    let b = blanks(c).min(1);
    let u = UNITS.iter().filter(|u| starts(&c[b..], u.0) && !letter(c.get(b + u.0.chars().count())) && !(b == 1 && u.0.len() == 1 && u.0 != "%")).max_by_key(|u| u.0.len())?;
    Some((b + u.0.chars().count(), u))
}
fn many(u: &(&str, &str, &str), one: bool) -> String {
    if one { u.1.into() } else if u.2.is_empty() { format!("{}s", u.1) } else { u.2.into() }
}

fn large(c: &[char]) -> Option<(usize, &'static str)> {
    let b = blanks(c).min(1);
    let word = longest(&c[b..], &[("million", "million"), ("billion", "billion"), ("trillion", "trillion"), ("thousand", "thousand")]).filter(|(n, _)| !letter(c.get(b + n)));
    let short = || longest(c, &[("M", "million"), ("bn", "billion"), ("B", "billion"), ("K", "thousand"), ("k", "thousand")]).filter(|(n, _)| !letter(c.get(*n)));
    word.map(|(n, w)| (b + n, w)).or_else(short)
}

fn month(c: &[char]) -> Option<(usize, usize)> {
    let word: String = c.iter().take_while(|c| c.is_ascii_alphabetic()).collect::<String>().to_lowercase();
    let n = word.len();
    let k = MONTHS.iter().position(|m| *m == word || (n == 3 && m.starts_with(&word)) || (word == "sept" && *m == "september"))?;
    // (may and march are other words too: only with a capital)
    if (word == "may" || word == "march" || word == "mar") && !c[0].is_ascii_uppercase() {
        return None;
    }
    Some((n + (n < 5 && c.get(n) == Some(&'.')) as usize, k))
}

fn day(c: &[char]) -> Option<(usize, String)> {
    let (n, d) = digits(c, false);
    if !(1..=2).contains(&n) || !(1..=31).contains(&d.parse::<u32>().ok()?) {
        return None;
    }
    let th = ["st", "nd", "rd", "th"].iter().any(|t| starts(&c[n..], t)) as usize * 2;
    (!letter(c.get(n + th)) && c.get(n + th) != Some(&':') && !(c.get(n + th) == Some(&'.') && c.get(n + th + 1).is_some_and(char::is_ascii_digit))).then(|| (n + th, ordinal(d.trim_start_matches('0'))))
}

/// January 5, 2012; 5 January 2012; 2012-01-05; December 2011.
fn date(c: &[char]) -> Option<(usize, String)> {
    let year_at = |c: &[char]| -> Option<(usize, String)> {
        let comma = (c.first() == Some(&',')) as usize;
        let b = blanks(&c[comma..]);
        let (n, d) = digits(&c[comma + b..], false);
        (b > 0 && is_year(&d) && !letter(c.get(comma + b + n))).then(|| (comma + b + n, format!("{} {}", if comma > 0 { "," } else { "" }, year(&d))))
    };
    if let Some((n, m)) = month(c) {
        let b = blanks(&c[n..]);
        if b == 0 {
            return None;
        }
        if let Some((k, d)) = day(&c[n + b..]) {
            let end = n + b + k;
            let (y, s) = year_at(&c[end..]).unwrap_or_default();
            return Some((end + y, format!("the {d} of {}{s}", MONTHS[m])));
        }
        let (k, d) = digits(&c[n + b..], false);
        return (is_year(&d) && !letter(c.get(n + b + k))).then(|| (n + b + k, format!("{} {}", MONTHS[m], year(&d))));
    }
    let (a, x) = digits(c, false);
    if is_year(&x) && c.get(a).is_some_and(|s| "-/.".contains(*s)) {
        let sep = c[a];
        let (b, y) = digits(&c[a + 1..], false);
        let (d, z) = if c.get(a + 1 + b) == Some(&sep) { digits(&c[a + 2 + b..], false) } else { return None };
        let end = a + 2 + b + d;
        let (m, k): (usize, u32) = (y.parse().ok()?, z.parse().ok()?);
        return ((1..=12).contains(&m) && (1..=31).contains(&k) && !letter(c.get(end))).then(|| (end, format!("the {} of {} {}", ordinal(&k.to_string()), MONTHS[m - 1], year(&x))));
    }
    let (k, d) = day(c)?;
    let b = blanks(&c[k..]);
    let of = if starts(&c[k + b..], "of ") { 3 } else { 0 };
    let (n, m) = month(&c[k + b + of..]).filter(|_| b > 0)?;
    let end = k + b + of + n;
    let (y, s) = year_at(&c[end..]).unwrap_or_default();
    Some((end + y, format!("the {d} of {}{s}", MONTHS[m])))
}

/// 8:05, 12:30 p.m., 10:00:05, 2 a.m.
fn time(c: &[char]) -> Option<(usize, String)> {
    let (a, h) = digits(c, false);
    if !(1..=2).contains(&a) || h.parse::<u32>().ok()? > 24 {
        return None;
    }
    let half = |c: &[char]| {
        let b = blanks(c).min(1);
        longest(&c[b..], &[("a.m.", "AM"), ("am", "AM"), ("AM", "AM"), ("A.M.", "AM"), ("p.m.", "PM"), ("pm", "PM"), ("PM", "PM"), ("P.M.", "PM")]).filter(|(n, _)| !letter(c.get(b + n))).map(|(n, w)| (b + n, w))
    };
    let hour = cardinal(h.trim_start_matches('0').to_owned().as_str().get(..).filter(|s| !s.is_empty()).unwrap_or("0"));
    let two = |c: &[char]| Some(digits(c, false)).filter(|(n, d)| *n == 2 && d.as_str() < "60").map(|m| m.1);
    if c.get(a) != Some(&':') {
        // (2.30 a.m.)
        if let Some(m) = c.get(a).filter(|p| **p == '.').and_then(|_| two(&c[a + 1..])) {
            let (n, w) = half(&c[a + 3..])?;
            return Some((a + 3 + n, if m == "00" { format!("{hour} {w}") } else { format!("{hour} {} {w}", below_hundred(&m)) }));
        }
        let (n, w) = half(&c[a..])?;
        return Some((a + n, format!("{hour} {w}")));
    }
    let m = two(&c[a + 1..])?;
    let mut end = a + 3;
    let mut s = String::new();
    if c.get(end) == Some(&':') {
        if let Some(x) = two(&c[end + 1..]) {
            end += 3;
            let n = |d: &str, name: &str| format!("{} {name}{}", cardinal(&d.parse::<u32>().unwrap_or(0).to_string()), if d.parse() == Ok(1) { "" } else { "s" });
            s = format!("{} {} and {}", n(&h, "hour"), n(&m, "minute"), n(&x, "second"));
        }
    }
    let noon = half(&c[end..]);
    if s.is_empty() {
        s = match m.as_str() {
            "00" if noon.is_some() => hour,
            "00" => format!("{hour} o'clock"),
            m => format!("{hour} {}", below_hundred(m)),
        };
    }
    if let Some((n, w)) = noon {
        return Some((end + n, format!("{s} {w}")));
    }
    Some((end, s))
}

/// $12.05: twelve dollars five cents; $1.2 million.
fn money(c: &[char]) -> Option<(usize, String)> {
    let m = MONEY.iter().find(|m| starts(c, m.0))?;
    let k = m.0.chars().count();
    let b = blanks(&c[k..]).min(1);
    let n = number(&c[k + b..], false)?;
    let end = k + b + n.len;
    if let Some((l, word)) = large(&c[end..]) {
        return Some((end + l, format!("{} {word} {}", n.words(), m.2)));
    }
    let name = |one: bool| if one { m.1 } else { m.2 };
    if n.part.is_empty() || n.part.bytes().all(|b| b == b'0') {
        return Some((end, format!("{} {}", cardinal(&n.whole), name(n.whole == "1"))));
    }
    if m.3.is_empty() || n.part.len() > 2 {
        return Some((end, format!("{} {}", decimal(&n.whole, n.part.trim_end_matches('0')), m.2)));
    }
    let cents: u32 = format!("{:0<2}", n.part).parse().ok()?;
    let small = format!("{} {}", cardinal(&cents.to_string()), if cents == 1 { m.3 } else { m.4 });
    let whole = n.whole.trim_start_matches('0');
    Some((end, if whole.is_empty() { small } else { format!("{} {} {small}", cardinal(whole), name(whole == "1")) }))
}

/// Digits told one by one: a telephone's groups, the numbers of machines.
fn spelled(c: &[char]) -> Option<(usize, String)> {
    let plus = (c.first() == Some(&'+')) as usize;
    let (mut end, mut parts) = (plus, Vec::new());
    loop {
        let (n, d) = digits(&c[end..], false);
        if n == 0 {
            break;
        }
        parts.push(d);
        end += n;
        if !(matches!(c.get(end), Some('-')) || (c.get(end) == Some(&' ') && (plus == 1 && parts.len() < 4))) || !c.get(end + 1).is_some_and(char::is_ascii_digit) {
            break;
        }
        end += 1;
    }
    let long = parts.iter().map(String::len).sum::<usize>();
    if !letter(c.get(end)) && ((parts.len() >= 3 && long >= 7) || (plus == 1 && long >= 7) || (parts.len() == 2 && parts[0].len() == 3 && parts[1].len() == 4)) {
        return Some((end, format!("{}{}", if plus > 0 { "plus " } else { "" }, parts.iter().map(|p| each(p)).collect::<Vec<_>>().join(", "))));
    }
    // 127.0.0.1
    let (mut end, mut parts) = (0, Vec::new());
    loop {
        let (n, d) = digits(&c[end..], false);
        if n == 0 {
            break;
        }
        parts.push(d);
        end += n;
        if c.get(end) != Some(&'.') || !c.get(end + 1).is_some_and(char::is_ascii_digit) {
            break;
        }
        end += 1;
    }
    (parts.len() >= 3).then(|| (end, parts.iter().map(|p| if parts.len() == 4 { each(p) } else { cardinal(p) }).collect::<Vec<_>>().join(if parts.len() == 4 { " dot " } else { " point " })))
}

/// 1/2, 23 4/5
fn fraction(c: &[char]) -> Option<(usize, String)> {
    let part = |c: &[char]| -> Option<(usize, String)> {
        let (a, x) = digits(c, false);
        if a == 0 || a > 3 || c.get(a) != Some(&'/') {
            return None;
        }
        let (b, y) = digits(&c[a + 1..], false);
        let end = a + 1 + b;
        let th = starts(&c[end..], "th") as usize * 2;
        if b == 0 || b > 3 || letter(c.get(end + th)) || c.get(end) == Some(&'/') || y.starts_with('0') {
            return None;
        }
        let one = x == "1";
        let below = match y.as_str() {
            "2" if one => "half".into(),
            "2" => "halves".into(),
            "4" => if one { "quarter".into() } else { "quarters".into() },
            _ => format!("{}{}", ordinal(&y), if one { "" } else { "s" }),
        };
        Some((end + th, format!("{} {below}", cardinal(&x))))
    };
    if let Some(f) = part(c) {
        return Some(f);
    }
    let (n, d) = digits(c, false);
    let (k, f) = part(c.get(n + 1..).filter(|_| n > 0 && c[n] == ' ')?)?;
    Some((n + 1 + k, format!("{} and {f}", cardinal(&d))))
}

pub(super) fn said(c: &[char], before: Option<char>, after: Option<char>) -> String {
    let mut out = String::new();
    let mut at = 0;
    // a number and what follows it: how long, the words
    let number_at = |s: &[char], own: bool| -> Option<(usize, String)> {
        if let Some(f) = date(s).or_else(|| time(s)).or_else(|| spelled(s)).or_else(|| fraction(s)) {
            return Some(f);
        }
        let n = number(s, own)?;
        let rest = &s[n.len..];
        let whole = n.part.is_empty() && !n.minus;
        // 1st, 12th; the 1990s, the '70s
        if whole && ["st", "nd", "rd", "th"].iter().any(|t| starts(rest, t)) && !letter(rest.get(2)) {
            return Some((n.len + 2, ordinal(&n.whole)));
        }
        if whole && n.whole.ends_with('0') && (is_year(&n.whole) || n.whole.len() == 2) && rest.first() == Some(&'s') && !letter(rest.get(1)) {
            let y = if n.whole.len() == 4 { year(&n.whole) } else { cardinal(&n.whole) };
            return Some((n.len + 1, if let Some(t) = y.strip_suffix('y') { format!("{t}ies") } else { format!("{y}s") }));
        }
        // 2-3 pounds, 5–10%
        if let (Some('-' | '–' | '—' | '~'), Some(m)) = (rest.first(), rest.get(1..).and_then(|r| number(r, false))) {
            let end = n.len + 1 + m.len;
            if !letter(s.get(end)) || unit(&s[end..]).is_some() {
                let years = is_year(&n.whole) && is_year(&m.whole) && whole && m.part.is_empty();
                let w = |x: &Number| if years { year(&x.whole) } else { x.words() };
                let mut e = end;
                let mut u = String::new();
                if let Some((k, x)) = unit(&s[end..]) {
                    e += k;
                    u = format!(" {}", many(x, false));
                }
                return Some((e, format!("{} to {}{u}", w(&n), w(&m))));
            }
        }
        if let Some((k, u)) = unit(rest) {
            return Some((n.len + k, format!("{} {}", n.words(), many(u, n.one()))));
        }
        if let Some((k, w)) = large(rest) {
            return Some((n.len + k, format!("{} {w}", n.words())));
        }
        // (letters right behind: a name such as 3D or 4K, said as it is spelled)
        if whole && is_year(&n.whole) && !s[..n.len].contains(&',') && !counts(rest) {
            return Some((n.len, year(&n.whole)));
        }
        Some((n.len, n.words()))
    };
    while at < c.len() {
        let s = &c[at..];
        let last = if at > 0 { Some(c[at - 1]) } else { before };
        let inside = last.is_some_and(|l| l.is_alphanumeric() || l == '_');
        let own = !inside && !last.is_some_and(|l| ").]%".contains(l));
        let first = s[0];
        let digit = first.is_ascii_digit() || (first == '.' && s.get(1).is_some_and(char::is_ascii_digit) && !inside);
        let signed = "-−".contains(first) && own && s.get(1).is_some_and(|d| d.is_ascii_digit() || *d == '.' && s.get(2).is_some_and(char::is_ascii_digit));
        let found = if digit || signed || (first == '+' && own && s.get(1).is_some_and(char::is_ascii_digit)) {
            // (inside a word the digits alone: "B2" is "B two")
            if inside && !last.is_some_and(|l| l.is_ascii_digit()) {
                let (n, d) = digits(s, false);
                (n > 0).then(|| (n, format!(" {}", if n > 3 { each(&d) } else { cardinal(&d) })))
            } else {
                number_at(s, own)
            }
        } else if !inside && first.is_alphabetic() {
            date(s).or_else(|| money(s)).or_else(|| longest(s, SHORT).filter(|(n, _)| s.get(*n).or(after.as_ref()).is_none_or(|x| !x.is_alphanumeric())).map(|(n, w)| (n, w.to_owned())))
        } else {
            money(s)
        };
        let found = found.or_else(|| {
            longest(s, &[("&", "and"), ("≈", "approximately"), ("≥", "is greater than or equal to"), ("≤", "is less than or equal to"), ("×", "times"), ("÷", "divided by"), ("±", "plus or minus"), ("½", "one half"), ("¼", "one quarter"), ("¾", "three quarters")]).map(|(n, w)| (n, w.to_owned()))
        });
        match found {
            Some((n, w)) => {
                let glued = out.chars().next_back().is_some_and(|l| l.is_alphanumeric());
                if glued && !w.starts_with(' ') {
                    out.push(' ');
                }
                out += if glued { &w } else { w.trim_start() };
                at += n;
                // (a word right behind a number)
                if c.get(at).is_some_and(|x| x.is_alphabetic()) {
                    out.push(' ');
                }
            }
            None => {
                out.push(first);
                at += 1;
            }
        }
    }
    out
}

/// Whether what follows a number is what it counts: a word in lower case that ends with s, "people", "of".
fn counts(c: &[char]) -> bool {
    let b = blanks(c);
    let w: String = c[b..].iter().take_while(|c| c.is_alphabetic()).collect();
    b == 1 && w.chars().next().is_some_and(char::is_lowercase) && ((w.len() > 3 && w.ends_with('s') && !["was", "does", "this", "less", "perhaps", "always"].contains(&w.as_str())) || ["people", "men", "women", "children", "feet"].contains(&w.as_str()))
}
