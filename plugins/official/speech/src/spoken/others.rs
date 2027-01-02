//! Whole numbers in the other languages the speech models are used in most. (What another language has for a number stays with the model.)

use super::digits;

pub(super) fn said(c: &[char], lang: &str) -> String {
    let say: fn(u64) -> String = match lang {
        "de" => german,
        "fr" => french,
        "es" => spanish,
        "it" => italian,
        "pt" => portuguese,
        "ru" => russian,
        "ja" => japanese,
        "ko" => korean,
        _ => return c.iter().collect(),
    };
    let mut out = String::new();
    let mut at = 0;
    while at < c.len() {
        let (n, d) = digits(&c[at..], false);
        let glued = at > 0 && (c[at - 1].is_ascii_alphabetic() || c[at - 1] == '.' || c[at - 1] == ',') || c.get(at + n).is_some_and(|x| (*x == '.' || *x == ',' || *x == ':' || *x == '/') && c.get(at + n + 1).is_some_and(char::is_ascii_digit));
        if n == 0 {
            out.push(c[at]);
            at += 1;
        } else if n > 12 || glued || (n > 1 && d.starts_with('0')) {
            // (3,14 / 08:30 / 1.000: several things in one)
            let all = c[at..].iter().enumerate().take_while(|(i, x)| x.is_ascii_digit() || (".,:/".contains(**x) && c.get(at + i + 1).is_some_and(char::is_ascii_digit))).count().max(n);
            out.extend(&c[at..at + all]);
            at += all;
        } else {
            out += &say(d.parse().unwrap_or(0));
            at += n;
        }
    }
    out
}

/// Cut into groups of three: (value, thousand's power), the largest first.
fn groups(n: u64) -> Vec<(u64, usize)> {
    (0..4).rev().map(|i| (n / 1000u64.pow(i as u32) % 1000, i)).filter(|g| g.0 > 0).collect()
}

fn german(n: u64) -> String {
    const S: [&str; 20] = ["null", "ein", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun", "zehn", "elf", "zwölf", "dreizehn", "vierzehn", "fünfzehn", "sechzehn", "siebzehn", "achtzehn", "neunzehn"];
    const T: [&str; 10] = ["", "", "zwanzig", "dreißig", "vierzig", "fünfzig", "sechzig", "siebzig", "achtzig", "neunzig"];
    let three = |n: u64, last: bool| {
        let mut s = String::new();
        if n >= 100 {
            s = format!("{}hundert", S[(n / 100) as usize]);
        }
        let r = (n % 100) as usize;
        s + &match r {
            0 => String::new(),
            1 if last => "eins".into(),
            1..=19 => S[r].into(),
            _ if r % 10 == 0 => T[r / 10].into(),
            _ => format!("{}und{}", S[r % 10], T[r / 10]),
        }
    };
    if n == 0 {
        return S[0].into();
    }
    let mut out = String::new();
    for (v, i) in groups(n) {
        match i {
            0 => out += &three(v, true),
            1 => out += &format!("{}tausend", three(v, false)),
            _ => {
                let (one, many) = if i == 2 { ("Million", "Millionen") } else { ("Milliarde", "Milliarden") };
                out += &if v == 1 { format!("eine {one} ") } else { format!("{} {many} ", three(v, false)) };
            }
        }
    }
    out.trim_end().to_owned()
}

fn french(n: u64) -> String {
    const S: [&str; 20] = ["zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix", "onze", "douze", "treize", "quatorze", "quinze", "seize", "dix-sept", "dix-huit", "dix-neuf"];
    const T: [&str; 7] = ["", "", "vingt", "trente", "quarante", "cinquante", "soixante"];
    fn two(r: usize, last: bool) -> String {
        match r {
            0 => String::new(),
            1..=19 => S[r].into(),
            20..=69 => match r % 10 {
                0 => T[r / 10].into(),
                1 => format!("{} et un", T[r / 10]),
                u => format!("{}-{}", T[r / 10], S[u]),
            },
            71 => "soixante et onze".into(),
            70..=79 => format!("soixante-{}", S[r - 60]),
            80 => if last { "quatre-vingts".into() } else { "quatre-vingt".into() },
            _ => format!("quatre-vingt-{}", S[r - 80]),
        }
    }
    if n == 0 {
        return S[0].into();
    }
    let three = |n: u64, last: bool| {
        let (h, r) = ((n / 100) as usize, (n % 100) as usize);
        let head = match h {
            0 => String::new(),
            1 => "cent".into(),
            _ => format!("{} cent{}", S[h], if r == 0 && last { "s" } else { "" }),
        };
        [head, two(r, last)].into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" ")
    };
    groups(n).into_iter().map(|(v, i)| match i {
        0 => three(v, true),
        1 if v == 1 => "mille".into(),
        1 => format!("{} mille", three(v, false)),
        _ => format!("{} {}{}", three(v, true), if i == 2 { "million" } else { "milliard" }, if v > 1 { "s" } else { "" }),
    }).collect::<Vec<_>>().join(" ")
}

fn spanish(n: u64) -> String {
    const S: [&str; 30] = [
        "cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez", "once", "doce", "trece", "catorce", "quince", "dieciséis", "diecisiete", "dieciocho", "diecinueve", "veinte", "veintiuno", "veintidós", "veintitrés",
        "veinticuatro", "veinticinco", "veintiséis", "veintisiete", "veintiocho", "veintinueve",
    ];
    const T: [&str; 10] = ["", "", "", "treinta", "cuarenta", "cincuenta", "sesenta", "setenta", "ochenta", "noventa"];
    const H: [&str; 10] = ["", "ciento", "doscientos", "trescientos", "cuatrocientos", "quinientos", "seiscientos", "setecientos", "ochocientos", "novecientos"];
    if n == 0 {
        return S[0].into();
    }
    // (`short`: in front of a noun, uno is un)
    let three = |n: u64, short: bool| {
        if n == 100 {
            return "cien".to_owned();
        }
        let (h, r) = ((n / 100) as usize, (n % 100) as usize);
        let mut two = match r {
            0 => String::new(),
            1..=29 => S[r].into(),
            _ if r % 10 == 0 => T[r / 10].into(),
            _ => format!("{} y {}", T[r / 10], S[r % 10]),
        };
        if short && two.ends_with("uno") {
            two = if r == 21 { "veintiún".into() } else { two[..two.len() - 1].to_owned() };
        }
        [H[h].to_owned(), two].into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" ")
    };
    let mut w = Vec::new();
    let millions = n / 1_000_000;
    if millions > 0 {
        w.push(if millions == 1 { "un millón".into() } else { format!("{} millones", if millions < 1000 { three(millions, true) } else { format!("{} mil{}", if millions / 1000 == 1 { String::new() } else { three(millions / 1000, true) }, if millions % 1000 > 0 { format!(" {}", three(millions % 1000, true)) } else { String::new() }).trim().to_owned() }) });
    }
    let (t, r) = (n / 1000 % 1000, n % 1000);
    if t > 0 {
        w.push(if t == 1 { "mil".into() } else { format!("{} mil", three(t, true)) });
    }
    if r > 0 {
        w.push(three(r, false));
    }
    w.join(" ")
}

fn italian(n: u64) -> String {
    const S: [&str; 20] = ["zero", "uno", "due", "tre", "quattro", "cinque", "sei", "sette", "otto", "nove", "dieci", "undici", "dodici", "tredici", "quattordici", "quindici", "sedici", "diciassette", "diciotto", "diciannove"];
    const T: [&str; 10] = ["", "", "venti", "trenta", "quaranta", "cinquanta", "sessanta", "settanta", "ottanta", "novanta"];
    if n == 0 {
        return S[0].into();
    }
    let three = |n: u64| {
        let (h, r) = ((n / 100) as usize, (n % 100) as usize);
        let mut s = match h {
            0 => String::new(),
            1 => "cento".into(),
            _ => format!("{}cento", S[h]),
        };
        s += &match r {
            0 => String::new(),
            1..=19 => S[r].into(),
            _ => match r % 10 {
                0 => T[r / 10].into(),
                u @ (1 | 8) => format!("{}{}", &T[r / 10][..T[r / 10].len() - 1], S[u]),
                3 => format!("{}tré", T[r / 10]),
                u => format!("{}{}", T[r / 10], S[u]),
            },
        };
        s
    };
    let mut out = String::new();
    for (v, i) in groups(n) {
        out += &match i {
            0 => three(v),
            1 if v == 1 => "mille".into(),
            1 => format!("{}mila", three(v)),
            _ if v == 1 => format!("un {} ", if i == 2 { "milione" } else { "miliardo" }),
            _ => format!("{} {} ", three(v), if i == 2 { "milioni" } else { "miliardi" }),
        };
    }
    out.trim_end().to_owned()
}

fn portuguese(n: u64) -> String {
    const S: [&str; 20] = ["zero", "um", "dois", "três", "quatro", "cinco", "seis", "sete", "oito", "nove", "dez", "onze", "doze", "treze", "catorze", "quinze", "dezesseis", "dezessete", "dezoito", "dezenove"];
    const T: [&str; 10] = ["", "", "vinte", "trinta", "quarenta", "cinquenta", "sessenta", "setenta", "oitenta", "noventa"];
    const H: [&str; 10] = ["", "cento", "duzentos", "trezentos", "quatrocentos", "quinhentos", "seiscentos", "setecentos", "oitocentos", "novecentos"];
    if n == 0 {
        return S[0].into();
    }
    let three = |n: u64| {
        if n == 100 {
            return "cem".to_owned();
        }
        let (h, r) = ((n / 100) as usize, (n % 100) as usize);
        let mut w = Vec::new();
        if h > 0 {
            w.push(H[h]);
        }
        if (1..20).contains(&r) {
            w.push(S[r]);
        } else if r > 0 {
            w.push(T[r / 10]);
            if r % 10 > 0 {
                w.push(S[r % 10]);
            }
        }
        w.join(" e ")
    };
    let g = groups(n);
    let last = g.len() - 1;
    let mut out = String::new();
    for (k, (v, i)) in g.into_iter().enumerate() {
        if k > 0 {
            out += if k == last && (v < 100 || v % 100 == 0) { " e " } else { " " };
        }
        out += &match i {
            0 => three(v),
            1 if v == 1 => "mil".into(),
            1 => format!("{} mil", three(v)),
            _ if v == 1 => if i == 2 { "um milhão".into() } else { "um bilhão".into() },
            _ => format!("{} {}", three(v), if i == 2 { "milhões" } else { "bilhões" }),
        };
    }
    out
}

fn russian(n: u64) -> String {
    const S: [&str; 20] = [
        "ноль", "один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять", "десять", "одиннадцать", "двенадцать", "тринадцать", "четырнадцать", "пятнадцать", "шестнадцать", "семнадцать", "восемнадцать", "девятнадцать",
    ];
    const T: [&str; 10] = ["", "", "двадцать", "тридцать", "сорок", "пятьдесят", "шестьдесят", "семьдесят", "восемьдесят", "девяносто"];
    const H: [&str; 10] = ["", "сто", "двести", "триста", "четыреста", "пятьсот", "шестьсот", "семьсот", "восемьсот", "девятьсот"];
    const N: [[&str; 3]; 4] = [["", "", ""], ["тысяча", "тысячи", "тысяч"], ["миллион", "миллиона", "миллионов"], ["миллиард", "миллиарда", "миллиардов"]];
    if n == 0 {
        return S[0].into();
    }
    let mut w: Vec<&str> = Vec::new();
    for (v, i) in groups(n) {
        let (h, r) = ((v / 100) as usize, (v % 100) as usize);
        w.push(H[h]);
        let small = if r < 20 {
            r
        } else {
            w.push(T[r / 10]);
            r % 10
        };
        // (a thousand is feminine)
        w.push(match (small, i) {
            (0, _) => "",
            (1, 1) => "одна",
            (2, 1) => "две",
            _ => S[small],
        });
        w.push(N[i][match (r / 10, r % 10) {
            (1, _) => 2,
            (_, 1) => 0,
            (_, 2..=4) => 1,
            _ => 2,
        }]);
    }
    w.into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" ")
}

/// Groups of four digits; `one`: whether a 1 is said in front of 千, 百, 十 and of a group's name.
fn by_four(n: u64, digit: [&str; 10], small: [&str; 4], large: [&str; 3], one: bool, between: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    for i in (0..3).rev() {
        let v = n / 10_000u64.pow(i as u32) % 10_000;
        if v == 0 {
            continue;
        }
        let mut s = String::new();
        for (k, unit) in [(1000, small[0]), (100, small[1]), (10, small[2]), (1, small[3])] {
            let d = (v / k % 10) as usize;
            if d == 0 {
                continue;
            }
            if d != 1 || k == 1 {
                s += digit[d];
            }
            s += unit;
        }
        if v == 1 && i == 1 && !one {
            s.clear();
        }
        s += large[i];
        out.push(s);
    }
    out.join(between)
}

fn japanese(n: u64) -> String {
    if n == 0 {
        return "ゼロ".into();
    }
    by_four(n, ["", "一", "二", "三", "四", "五", "六", "七", "八", "九"], ["千", "百", "十", ""], ["", "万", "億"], true, "")
}

fn korean(n: u64) -> String {
    if n == 0 {
        return "영".into();
    }
    by_four(n, ["", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구"], ["천", "백", "십", ""], ["", "만", "억"], false, " ")
}
