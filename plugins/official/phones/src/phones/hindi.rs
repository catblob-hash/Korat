//! Hindi from Devanagari, by rules of our own (nothing of espeak-ng): the script says every sound but where the vowel a consonant has by itself is dropped. The symbols are those Kokoro's Hindi voices were taught
//! with, as far as published examples show them (`nəmˈʌsteː`): palatals as c and ɟ, a stressed short a as ʌ, dentals as t and d.

/// A consonant: its symbols, and the nasal an anusvara in front of it stands for.
fn consonant(c: char) -> Option<(&'static str, &'static str)> {
    Some(match c {
        'क' => ("k", "ŋ"),
        'ख' => ("kʰ", "ŋ"),
        'ग' => ("ɡ", "ŋ"),
        'घ' => ("ɡʰ", "ŋ"),
        'ङ' => ("ŋ", "ŋ"),
        'च' => ("c", "ɲ"),
        'छ' => ("cʰ", "ɲ"),
        'ज' => ("ɟ", "ɲ"),
        'झ' => ("ɟʰ", "ɲ"),
        'ञ' => ("ɲ", "ɲ"),
        'ट' => ("ʈ", "ɳ"),
        'ठ' => ("ʈʰ", "ɳ"),
        'ड' => ("ɖ", "ɳ"),
        'ढ' => ("ɖʰ", "ɳ"),
        'ण' => ("ɳ", "ɳ"),
        'त' => ("t", "n"),
        'थ' => ("tʰ", "n"),
        'द' => ("d", "n"),
        'ध' => ("dʰ", "n"),
        'न' => ("n", "n"),
        'प' => ("p", "m"),
        'फ' => ("pʰ", "m"),
        'ब' => ("b", "m"),
        'भ' => ("bʰ", "m"),
        'म' => ("m", "m"),
        'य' => ("j", ""),
        'र' => ("ɾ", ""),
        'ल' => ("l", ""),
        'व' => ("ʋ", ""),
        'श' | 'ष' => ("ʃ", ""),
        'स' => ("s", ""),
        'ह' => ("h", ""),
        'ळ' => ("l", ""),
        _ => return None,
    })
}

/// ... with a dot below it.
fn dotted(c: char) -> Option<&'static str> {
    Some(match c {
        'क' => "q",
        'ख' => "x",
        'ग' => "ɣ",
        'ज' => "z",
        'ड' => "ɽ",
        'ढ' => "ɽʰ",
        'फ' => "f",
        'य' => "j",
        _ => return None,
    })
}

fn vowel(c: char) -> Option<&'static str> {
    Some(match c {
        'अ' => "ə",
        'आ' | 'ा' => "aː",
        'इ' | 'ि' => "ɪ",
        'ई' | 'ी' => "iː",
        'उ' | 'ु' => "ʊ",
        'ऊ' | 'ू' => "uː",
        'ऋ' | 'ृ' => "ɾɪ",
        'ए' | 'े' => "eː",
        'ऐ' | 'ै' => "ɛː",
        'ऑ' | 'ॉ' | 'औ' | 'ौ' => "ɔː",
        'ओ' | 'ो' => "oː",
        'ऍ' | 'ॅ' => "æ",
        _ => return None,
    })
}

pub fn is_letter(c: char) -> bool {
    ('\u{900}'..='\u{963}').contains(&c) || ('\u{970}'..='\u{97f}').contains(&c) || c == '\u{200d}' || c == '\u{200c}'
}

pub fn digit(c: char) -> Option<u32> {
    ('०'..='९').contains(&c).then(|| c as u32 - '०' as u32)
}

/// Said along with the word before or behind them.
const SMALL: &[&str] = &["का", "की", "के", "को", "से", "ने", "में", "पर", "है", "हैं", "और", "भी", "कि", "ही", "तो", "या"];

pub fn word(w: &str) -> String {
    // the letters with a dot of their own as letter and dot
    let c: Vec<char> = w.chars().filter(|c| !matches!(c, '\u{200c}' | '\u{200d}')).flat_map(|c| match "\u{958}\u{959}\u{95a}\u{95b}\u{95c}\u{95d}\u{95e}\u{95f}".chars().position(|d| d == c) {
        Some(k) => vec!["कखगजडढफय".chars().nth(k).unwrap_or(c), '़'],
        None => vec![c],
    }).collect();
    // sounds: consonants, vowels ("ə" unwritten: may fall)
    #[derive(Clone)]
    struct Sound {
        s: String,
        vowel: bool,
        own: bool,
    }
    let mut o: Vec<Sound> = vec![];
    let mut i = 0;
    while i < c.len() {
        if let Some((s, _)) = consonant(c[i]) {
            let dot = c.get(i + 1) == Some(&'़');
            let mut s = if dot { dotted(c[i]).unwrap_or(s) } else { s };
            let mut k = i + 1 + dot as usize;
            // (written j + ñ, said gy)
            if c[i] == 'ज' && c.get(k) == Some(&'्') && c.get(k + 1) == Some(&'ञ') {
                o.push(Sound { s: "ɡ".into(), vowel: false, own: false });
                s = "j";
                k += 2;
            }
            o.push(Sound { s: s.into(), vowel: false, own: false });
            match c.get(k) {
                Some('्') => k += 1,
                Some(v) if vowel(*v).is_some() && !('अ'..='औ').contains(v) => {
                    o.push(Sound { s: vowel(*v).unwrap().into(), vowel: true, own: false });
                    k += 1;
                }
                _ => o.push(Sound { s: "ə".into(), vowel: true, own: true }),
            }
            i = k;
            continue;
        }
        match c[i] {
            'ं' | 'ँ' => {
                let next = c.get(i + 1).and_then(|n| consonant(*n)).map_or("", |n| n.1);
                match o.last_mut().filter(|l| l.vowel) {
                    Some(l) if next.is_empty() || c[i] == 'ँ' => {
                        l.own = false;
                        let at = l.s.chars().next().map_or(0, char::len_utf8);
                        l.s.insert(at, '\u{303}');
                    }
                    Some(l) => {
                        l.own = false;
                        o.push(Sound { s: next.into(), vowel: false, own: false });
                    }
                    None => {}
                }
            }
            'ः' => o.push(Sound { s: "h".into(), vowel: false, own: false }),
            v => {
                if let Some(s) = vowel(v) {
                    o.push(Sound { s: s.into(), vowel: true, own: false });
                }
            }
        }
        i += 1;
    }
    // the unwritten vowel falls at the end of a word (not behind two consonants before y, r, l, v: मित्र keeps none either in speech), and from the end on between a vowel with one consonant and one consonant with a vowel
    let vowels = o.iter().filter(|s| s.vowel).count();
    if vowels > 1 && o.last().is_some_and(|l| l.own) {
        o.pop();
    }
    let mut k = o.len();
    while k > 0 {
        k -= 1;
        let one = |a: Option<&Sound>, b: Option<&Sound>| a.is_some_and(|s| !s.vowel) && b.is_some_and(|s| s.vowel);
        if o[k].own && k >= 2 && one(o.get(k - 1), o.get(k - 2)) && one(o.get(k + 1), o.get(k + 2)) {
            o.remove(k);
        }
    }
    // stress: the last heavy syllable but the final one (a long vowel, or two consonants behind it), else the first
    let v: Vec<usize> = (0..o.len()).filter(|&i| o[i].vowel).collect();
    let mut out = String::new();
    let heavy = |n: usize| o[v[n]].s.contains('ː') || v.get(n + 1).is_some_and(|b| b - v[n] > 2);
    let main = (0..v.len().saturating_sub(1)).rev().find(|&n| heavy(n)).unwrap_or(0);
    for (i, s) in o.iter().enumerate() {
        if v.get(main) == Some(&i) && !SMALL.contains(&w) {
            // (ri, written as a vowel)
            let (r, rest) = s.s.strip_prefix('ɾ').map_or(("", s.s.as_str()), |r| ("ɾ", r));
            out += r;
            out.push('ˈ');
            out += &if s.s.starts_with('ə') { rest.replacen('ə', "ʌ", 1) } else { rest.to_owned() };
        } else {
            if s.s.starts_with("aː") && v.last() == Some(&i) && v.len() > main + 2 {
                out.push('ˌ');
            }
            out += &s.s;
        }
    }
    out
}

pub fn number(n: u64) -> String {
    const SMALL: [&str; 100] = [
        "शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ", "दस", "ग्यारह", "बारह", "तेरह", "चौदह", "पंद्रह", "सोलह", "सत्रह", "अठारह", "उन्नीस", "बीस", "इक्कीस", "बाईस", "तेईस", "चौबीस", "पच्चीस", "छब्बीस", "सत्ताईस", "अट्ठाईस", "उनतीस",
        "तीस", "इकतीस", "बत्तीस", "तैंतीस", "चौंतीस", "पैंतीस", "छत्तीस", "सैंतीस", "अड़तीस", "उनतालीस", "चालीस", "इकतालीस", "बयालीस", "तैंतालीस", "चौवालीस", "पैंतालीस", "छियालीस", "सैंतालीस", "अड़तालीस", "उनचास", "पचास", "इक्यावन", "बावन", "तिरपन", "चौवन",
        "पचपन", "छप्पन", "सत्तावन", "अट्ठावन", "उनसठ", "साठ", "इकसठ", "बासठ", "तिरसठ", "चौंसठ", "पैंसठ", "छियासठ", "सड़सठ", "अड़सठ", "उनहत्तर", "सत्तर", "इकहत्तर", "बहत्तर", "तिहत्तर", "चौहत्तर", "पचहत्तर", "छिहत्तर", "सतहत्तर", "अठहत्तर", "उन्यासी",
        "अस्सी", "इक्यासी", "बयासी", "तिरासी", "चौरासी", "पचासी", "छियासी", "सत्तासी", "अट्ठासी", "नवासी", "नब्बे", "इक्यानवे", "बानवे", "तिरानवे", "चौरानवे", "पचानवे", "छियानवे", "सत्तानवे", "अट्ठानवे", "निन्यानवे",
    ];
    for (one, name) in [(10_000_000, "करोड़"), (100_000, "लाख"), (1000, "हज़ार"), (100, "सौ")] {
        if n >= one {
            let rest = n % one;
            return format!("{} {name}{}", number(n / one), if rest > 0 { format!(" {}", number(rest)) } else { String::new() });
        }
    }
    SMALL[n as usize].into()
}
