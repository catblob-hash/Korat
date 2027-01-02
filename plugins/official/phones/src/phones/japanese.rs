//! Japanese kana as phonemes, with the table Kokoro 1.0 was taught with (hexgrad/misaki, Apache-2.0: misaki/cutlet.py, from
//! polm/cutlet, MIT; numbers by misaki/num2kana.py, MIT). The official way reads kanji too, with MeCab and UniDic: hundreds of
//! megabytes, not here. What UniDic does to kana is done by rule: long vowels, the particles は and へ. Words are what stands
//! between spaces.

use super::chars::{digit, space};
use unicode_normalization_alignments::UnicodeNormalization;

/// A kana, or two that make one sound, and its phonemes.
const KANA: &str = "\
ぁa あa ぃi いi ぅɯ うɯ ぇe えe ぉo おo かka がɡa きkʲi ぎɡʲi くkɯ ぐɡɯ けke げɡe こko ごɡo さsa ざʣa しɕi じʥi すsɨ ずzɨ せse ぜʣe そso ぞʣo たta だda ちʨi ぢʥi つʦɨ づzɨ てte でde とto どdo \
なna にɲi ぬnɯ ねne のno はha ばba ぱpa ひçi びbʲi ぴpʲi ふɸɯ ぶbɯ ぷpɯ へhe べbe ぺpe ほho ぼbo ぽpo まma みmʲi むmɯ めme もmo ゃja やja ゅjɯ ゆjɯ ょjo よjo らɾa りɾʲi るɾɯ れɾe ろɾo ゎβa \
わβa ゐi ゑe をo ゔvɯ ゕka ゖke ヷva ヸvʲi ヹve ヺvo いぇje うぃβi うぇβe うぉβo きぇkʲe きゃkʲa きゅkʲɨ きょkʲo ぎゃɡʲa ぎゅɡʲɨ ぎょɡʲo くぁkᵝa くぃkᵝi くぇkᵝe くぉkᵝo ぐぁɡᵝa ぐぃɡᵝi ぐぇɡᵝe ぐぉɡᵝo \
しぇɕe しゃɕa しゅɕɨ しょɕo じぇʥe じゃʥa じゅʥɨ じょʥo ちぇʨe ちゃʨa ちゅʨɨ ちょʨo ぢゃʥa ぢゅʥɨ ぢょʥo つぁʦa つぃʦʲi つぇʦe つぉʦo てぃtʲi てゅtʲɨ でぃdʲi でゅdʲɨ とぅtɯ どぅdɯ にぇɲe にゃɲa にゅɲɨ にょɲo \
ひぇçe ひゃça ひゅçɨ ひょço びゃbʲa びゅbʲɨ びょbʲo ぴゃpʲa ぴゅpʲɨ ぴょpʲo ふぁɸa ふぃɸʲi ふぇɸe ふぉɸo ふゅɸʲɨ ふょɸʲo みゃmʲa みゅmʲɨ みょmʲo りゃɾʲa りゅɾʲɨ りょɾʲo ゔぁva ゔぃvʲi ゔぇve ゔぉvo ゔゅbʲɨ \
ゔょbʲo";

fn sound(kana: &str) -> Option<&'static str> {
    KANA.split(' ').find_map(|k| k.strip_prefix(kana).filter(|r| !r.starts_with(is_kana)))
}

fn is_kana(c: char) -> bool {
    ('\u{3041}'..='\u{30ff}').contains(&c)
}

fn small(c: char) -> bool {
    "ゃゅょぁぃぅぇぉ".contains(c)
}

fn vowel(kana: char) -> Option<char> {
    sound(kana.encode_utf8(&mut [0; 4])).and_then(|s| s.chars().next_back())
}

/// The first word that needs a dictionary to be read.
pub fn kanji(text: &str) -> Option<String> {
    let han = |c: char| c == '々' || c == '〇' || ('\u{3400}'..='\u{9fff}').contains(&c) || ('\u{f900}'..='\u{faff}').contains(&c) || ('\u{20000}'..'\u{33480}').contains(&c);
    let word: String = text.chars().skip_while(|&c| !han(c)).take_while(|&c| han(c)).collect();
    (!word.is_empty()).then_some(word)
}

/// A number in hiragana.
fn number(digits: &str) -> String {
    const ONES: [&str; 10] = ["", "いち", "に", "さん", "よん", "ご", "ろく", "なな", "はち", "きゅう"];
    let d = digits.trim_start_matches('0');
    if d.is_empty() {
        return "ぜろ".to_owned();
    }
    let one = |b: u8| ONES[(b - b'0') as usize];
    if d.len() > 12 {
        return digits.bytes().map(|b| if b == b'0' { "ぜろ" } else { one(b) }).collect();
    }
    let group = |g: &str, large: bool| {
        let mut out = String::new();
        for (i, b) in g.bytes().enumerate().filter(|x| x.1 != b'0') {
            let place = g.len() - i;
            let said = match (place, b) {
                (4, b'1') if large => "いっせん",
                (4, b'1') => "せん",
                (4, b'3') => "さんぜん",
                (4, b'8') => "はっせん",
                (3, b'1') => "ひゃく",
                (3, b'3') => "さんびゃく",
                (3, b'6') => "ろっぴゃく",
                (3, b'8') => "はっぴゃく",
                (2, b'1') => "じゅう",
                _ => {
                    out += one(b);
                    ["", "じゅう", "ひゃく", "せん"][place - 1]
                }
            };
            out += said;
        }
        out
    };
    let mut out = String::new();
    let mut from = 0;
    let groups = d.len().div_ceil(4);
    for i in (0..groups).rev() {
        let to = d.len() - 4 * i;
        let g = group(&d[from..to], groups > 1);
        from = to;
        if !g.is_empty() {
            out += &g;
            out += ["", "まん", "おく"][i];
        }
    }
    out
}

/// A word in hiragana as it is spoken: long vowels, は and へ behind a word.
fn spoken(word: &str, hiragana: bool) -> Vec<char> {
    let mut c: Vec<char> = word.chars().collect();
    let n = c.len();
    if !hiragana {
        return c;
    }
    if word != "はは" {
        match c[n - 1] {
            'は' => c[n - 1] = 'わ',
            'へ' => c[n - 1] = 'え',
            _ => {}
        }
    }
    for i in 1..n {
        let before = if c[i - 1] == 'ー' { None } else { vowel(c[i - 1]) };
        let long = match c[i] {
            'あ' => before == Some('a'),
            'い' => matches!(before, Some('i' | 'e')),
            'う' => matches!(before, Some('ɯ' | 'ɨ' | 'o')),
            'え' => before == Some('e'),
            'お' => before == Some('o'),
            _ => false,
        };
        if long && !c.get(i + 1).is_some_and(|&x| small(x)) {
            c[i] = 'ー';
        }
    }
    c
}

fn sounds(c: &[char]) -> String {
    let mut out = String::new();
    let two = |a: char, b: char| sound(&[a, b].iter().collect::<String>());
    for (i, &k) in c.iter().enumerate() {
        let before = i.checked_sub(1).map(|j| c[j]);
        let next = c.get(i + 1).copied();
        let own = |k: char| sound(k.encode_utf8(&mut [0; 4])).unwrap_or("");
        if let Some(s) = before.and_then(|b| two(b, k)) {
            out += s;
        } else if next.is_some_and(|n| two(k, n).is_some()) {
        } else if let Some(n) = next.filter(|&n| small(n)) {
            // (two that no table has: the first one without its vowel)
            let s = own(k);
            out += &s[..s.char_indices().next_back().map_or(0, |x| x.0)];
            out += own(n);
        } else {
            out += match k {
                _ if small(k) => "",
                'ー' => "ː",
                'っ' if next.is_some() => "ʔ",
                'っ' => "",
                'ん' => match next.map(own).unwrap_or("") {
                    n if n.starts_with(['m', 'p', 'b']) => "m",
                    n if n.starts_with(['k', 'ɡ']) => "ŋ",
                    n if n.starts_with(['ɲ', 'ʨ', 'ʥ']) => "ɲ",
                    n if n.starts_with(['n', 't', 'd', 'ɾ', 'z']) => "n",
                    _ => "ɴ",
                },
                k => own(k),
            };
        }
    }
    out
}

/// Kana, numbers and signs as phonemes; Latin letters stay as they stand.
pub fn say(text: &str) -> String {
    let text: String = text.nfkc().map(|(c, _)| c).collect();
    let c: Vec<char> = text.chars().collect();
    #[derive(PartialEq, Clone, Copy)]
    enum Of {
        Space,
        Kana,
        Digits,
        Latin,
        Sign,
    }
    let of = |c: char| {
        if space(c) || c == '・' {
            Of::Space
        } else if is_kana(c) {
            Of::Kana
        } else if digit(c).is_some() {
            Of::Digits
        } else if c.is_alphabetic() {
            Of::Latin
        } else {
            Of::Sign
        }
    };
    let mut out = String::new();
    let mut i = 0;
    while i < c.len() {
        let k = of(c[i]);
        let n = if k == Of::Sign { 1 } else { c[i..].iter().take_while(|&&x| of(x) == k).count() };
        let run = &c[i..i + n];
        i += n;
        let gap = |out: &mut String| {
            if !out.is_empty() && !out.ends_with([' ', '“', '(']) {
                out.push(' ');
            }
        };
        match k {
            Of::Space => gap(&mut out),
            Of::Kana => {
                // ァ .. ヶ are 0x60 behind ぁ .. ゖ
                let hiragana = run.iter().any(|x| ('ぁ'..='ゖ').contains(x));
                let word: String = run.iter().map(|&x| if ('ァ'..='ヶ').contains(&x) { char::from_u32(x as u32 - 0x60).unwrap_or(x) } else { x }).collect();
                out += &sounds(&spoken(&word, hiragana));
            }
            Of::Digits => {
                gap(&mut out);
                let d: String = run.iter().filter_map(|&x| digit(x)).filter_map(|d| char::from_digit(d, 10)).collect();
                out += &sounds(&spoken(&number(&d), true));
            }
            Of::Latin => {
                gap(&mut out);
                out.extend(run);
            }
            Of::Sign => {
                let s = match run[0] {
                    '。' => '.',
                    '、' => ',',
                    '「' | '『' | '«' => '“',
                    '」' | '』' | '»' => '”',
                    '〜' | '~' => '—',
                    s => s,
                };
                if s == '“' {
                    gap(&mut out);
                } else if out.ends_with(' ') && !"-—\"".contains(s) {
                    out.pop();
                }
                out.push(s);
                if "”.,?!:;".contains(s) {
                    out.push(' ');
                }
            }
        }
    }
    out.trim().to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_in_kana() {
        for (d, k) in [("0", "ぜろ"), ("7", "なな"), ("10", "じゅう"), ("21", "にじゅういち"), ("300", "さんびゃく"), ("1000", "せん"), ("8603", "はっせんろっぴゃくさん"), ("10000", "いちまん"), ("11000", "いちまんいっせん"), ("200000000", "におく")] {
            assert_eq!(number(d), k);
        }
    }

    #[test]
    fn kana_as_misaki_has_them() {
        for (t, p) in [
            ("こんにちは", "koɲɲiʨiβa"),
            ("ありがとう ございます。", "aɾʲiɡatoː ɡoʣaimasɨ."),
            ("せんせい は がっこう へ いきます", "seɴseː βa ɡaʔkoː e ikʲimasɨ"),
            ("シャツ、キャット！", "ɕaʦɨ, kʲaʔto!"),
            ("「さんぽ」", "“sampo”"),
            ("ラーメンを 3つ", "ɾaːmeɴo saɴʦɨ"),
            ("ふぁいと", "ɸaito"),
        ] {
            assert_eq!(say(t), p, "{t}");
        }
    }

    #[test]
    fn kanji_are_named() {
        assert_eq!(kanji("これは日本語です"), Some("日本語".to_owned()));
        assert_eq!(kanji("これは です。、ー"), None);
    }
}
