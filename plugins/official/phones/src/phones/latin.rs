//! Spanish, Italian and Brazilian Portuguese from their spelling, by rules of our own (school grammar; no dictionary, nothing of espeak-ng, whose phonemes Kokoro's voices of these languages were taught with). The
//! symbols are the ones it was taught: IPA, the stress in front of the vowel, and misaki's letters for falling diphthongs (I aɪ, A eɪ, W aʊ, Y ɔɪ, O oʊ). What spelling does not say is guessed: Italian's stress
//! where it is not on the last but one syllable, open and closed e and o. A word that comes out wrong is written between slashes.

use super::Lang;

/// A sound of a word: its symbols, whether it carries a syllable, whether the spelling stresses it.
struct Sound {
    s: String,
    vowel: bool,
    accent: bool,
}

struct Word {
    out: Vec<Sound>,
}

impl Word {
    fn put(&mut self, s: &str) {
        if !s.is_empty() {
            self.out.push(Sound { s: s.into(), vowel: false, accent: false });
        }
    }
    fn vowel(&mut self, s: &str, accent: bool) {
        self.out.push(Sound { s: s.into(), vowel: true, accent });
    }
    /// i or u behind a vowel: one sound with it, where they are a falling diphthong.
    fn glide(&mut self, to: char) -> bool {
        let Some(l) = self.out.last_mut().filter(|l| l.vowel) else { return false };
        let new = match (l.s.as_str(), to) {
            ("a", 'i') => "I",
            ("e", 'i') => "A",
            ("ɛ", 'i') => "ɛɪ",
            ("o", 'i') => "oɪ",
            ("ɔ", 'i') => "Y",
            ("a", 'u') => "W",
            ("e", 'u') => "eʊ",
            ("ɛ", 'u') => "ɛʊ",
            ("o", 'u') => "O",
            ("ɔ", 'u') => "ɔʊ",
            _ => return false,
        };
        l.s = new.into();
        true
    }
    fn vowels(&self) -> Vec<usize> {
        (0..self.out.len()).filter(|&i| self.out[i].vowel).collect()
    }
    /// The word with a mark in front of sound `at`.
    fn stressed(&self, at: Option<usize>) -> String {
        self.out.iter().enumerate().flat_map(|(i, s)| [if Some(i) == at { "ˈ" } else { "" }, s.s.as_str()]).collect()
    }
}

fn is_vowel(c: char) -> bool {
    "aeiouáéíóúàèìòùâêôãõü".contains(c)
}

/// The syllable the spelling stresses: an accent, else the last but `behind` of them.
fn stress(w: &Word, behind: usize) -> Option<usize> {
    let v = w.vowels();
    w.out.iter().rposition(|s| s.vowel && s.accent).or_else(|| v.len().checked_sub(behind + 1).or(v.len().checked_sub(1)).map(|k| v[k]))
}

fn spanish(word: &str) -> String {
    const SMALL: &[&str] = &["el", "la", "los", "las", "un", "de", "del", "al", "y", "e", "o", "u", "que", "en", "con", "por", "su", "sus", "mi", "tu", "se", "me", "te", "lo", "le", "les", "nos", "a", "ni", "si", "es", "una", "al", "ha"];
    if word == "y" {
        return "i".into();
    }
    if let Some(root) = word.strip_suffix("mente").filter(|r| r.chars().count() > 3) {
        return spanish(root).replace('ˈ', "ˌ") + "mˈente";
    }
    let c: Vec<char> = word.chars().collect();
    let at = |i: usize| c.get(i).copied().unwrap_or(' ');
    let mut w = Word { out: vec![] };
    let mut i = 0;
    while i < c.len() {
        let (p, x, n) = (if i > 0 { c[i - 1] } else { ' ' }, c[i], at(i + 1));
        let soft = "eiéí".contains(n);
        let mut took = 1;
        match x {
            'a' | 'á' => w.vowel("a", x == 'á'),
            'e' | 'é' => w.vowel("e", x == 'é'),
            'o' | 'ó' => w.vowel("o", x == 'ó'),
            'í' => w.vowel("i", true),
            'ú' => w.vowel("u", true),
            'y' if n == ' ' && is_vowel(p) => {
                if !w.glide('i') {
                    w.vowel("i", false);
                }
            }
            'i' | 'u' | 'ü' => {
                let (g, v) = if x == 'i' { ("j", "i") } else { ("w", "u") };
                if is_vowel(n) && n != x || n == 'y' && at(i + 2) == ' ' {
                    w.put(g);
                } else if !(is_vowel(p) && w.glide(if x == 'i' { 'i' } else { 'u' })) {
                    w.vowel(v, false);
                }
            }
            'b' | 'v' => w.put(if i == 0 || "mn".contains(p) { "b" } else { "β" }),
            'c' if n == 'h' => { w.put("ʧ"); took = 2; }
            'c' => w.put(if soft { "θ" } else { "k" }),
            'z' => w.put("θ"),
            'd' => w.put(if i == 0 || "nl".contains(p) { "d" } else { "ð" }),
            'g' if soft => w.put("x"),
            'g' => {
                w.put(if i == 0 || p == 'n' { "ɡ" } else { "ɣ" });
                if n == 'u' && "eiéí".contains(at(i + 2)) { took = 2; }
            }
            'q' => { w.put("k"); took = if n == 'u' { 2 } else { 1 }; }
            'j' => w.put("x"),
            'h' => {}
            'l' if n == 'l' => { w.put("ʎ"); took = 2; }
            'ñ' => w.put("ɲ"),
            'n' => w.put(if "gjkq".contains(n) || n == 'c' && !"eiéíh".contains(at(i + 2)) { "ŋ" } else if "bvpm".contains(n) { "m" } else { "n" }),
            'r' if n == 'r' => { w.put("r"); took = 2; }
            'r' => w.put(if i == 0 || "nls".contains(p) { "r" } else { "ɾ" }),
            'x' => w.put(if i == 0 { "s" } else { "ks" }),
            'y' => w.put("ʝ"),
            'w' => w.put("w"),
            c => w.put(&c.to_string()),
        }
        i += took;
    }
    let open = c.last().is_some_and(|&l| is_vowel(l) || l == 'n' || l == 's');
    let s = if SMALL.contains(&word) { None } else { stress(&w, open as usize) };
    w.stressed(s)
}

fn italian(word: &str) -> String {
    const SMALL: &[&str] = &["il", "lo", "la", "i", "gli", "le", "un", "di", "a", "da", "in", "con", "su", "per", "tra", "fra", "e", "ed", "o", "che", "si", "mi", "ti", "ci", "vi", "ne", "non", "se", "ma", "del", "dal", "al", "nel", "sul",
        "l", "d", "dell", "all", "dall", "nell", "sull", "s", "dei", "ai", "agli", "alla", "alle", "allo", "della", "delle", "dello", "degli", "dalla", "dalle", "dallo", "dai", "dagli", "nella", "nelle", "nello", "nei", "negli", "sulla", "sulle", "sullo", "sui", "sugli",
        "una", "uno", "è", "ha", "ho", "col"];
    // the last but two: endings, and common words
    const THIRD: &[&str] = &["issimo", "issima", "issimi", "issime", "abile", "ibile", "abili", "ibili", "ico", "ica", "ici", "iche", "ologo", "ologi", "ografo", "ometro", "esimo", "esima", "evole", "evoli", "aneo", "anea", "aggine", "udine", "udini",
        // (verbs of many)
        "avano", "evano", "ivano", "assero", "essero", "issero", "ono"];
    const THIRD_WORDS: &[&str] = &["essere", "opera", "numero", "numeri", "popolo", "popoli", "telefono", "subito", "sabato", "anima", "albero", "alberi", "camera", "camere", "lettera", "lettere", "macchina", "macchine", "pagina", "pagine", "tavolo",
        "secolo", "secoli", "piccolo", "piccola", "piccoli", "piccole", "giovane", "giovani", "ultimo", "ultima", "ultimi", "prossimo", "prossima", "minimo", "massimo", "facile", "difficile", "simile", "utile", "semplice", "semplici", "vivere",
        "scrivere", "leggere", "prendere", "chiedere", "mettere", "perdere", "vendere", "credere", "correre", "ridere", "rispondere", "nascere", "crescere", "conoscere", "muovere", "tavola", "isola", "favola", "regola", "scatola", "nuvola", "angelo",
        "ordine", "origine", "immagine", "uomini", "giovedi", "domenica", "dodici", "tredici", "quattordici", "quindici", "sedici", "undici", "zucchero", "povero", "libero", "libera", "genere", "cenere", "polvere", "vengono", "sono", "possono",
        "vogliono", "devono", "fanno", "dicono", "prendono", "vivono", "tempio", "attimo", "limite", "termine", "interprete", "aereo", "aerei", "autobus", "scegliere", "togliere", "cogliere", "raccogliere", "sciogliere", "stomaco", "sindaco", "monaco", "napoli", "modena", "genova", "padova", "taranto", "cantano", "parlano", "mangiano", "lavorano", "giocano", "aspettano", "arrivano", "tornano", "restano", "trovano", "pensano", "guardano", "portano", "passano", "diventano", "cercano", "chiamano", "comprano",
        "usano", "studiano", "ballano", "entrano", "possano", "vengano", "abbiano", "erano", "fossero", "avessero"];
    // the i is said, and stressed
    const LONG_I: &[&str] = &["logia", "logie", "grafia", "grafie", "nomia", "nomie", "sofia", "patia", "mania", "archia", "crazia", "energia", "energie", "allergia", "magia", "bugia", "farmacia", "polizia", "follia", "malattia", "malattie", "compagnia", "teoria", "eria", "erie", "fantasia",
        "poesia"];
    const LONG_I_WORDS: &[&str] = &["zia", "zio", "mia", "mio", "mie", "via", "vie", "dio", "scia", "spia", "pio", "pia", "rio"];
    // (materia, seria: not they)
    const NOT_LONG: &[&str] = &["materia", "materie", "miseria", "miserie", "seria", "serie", "arteria", "arterie", "feria", "ferie", "varia", "varie"];
    let c: Vec<char> = word.chars().collect();
    let at = |i: usize| c.get(i).copied().unwrap_or(' ');
    let long_i = (LONG_I_WORDS.contains(&word) || LONG_I.iter().any(|e| word.ends_with(e)) && !NOT_LONG.contains(&word)).then(|| c.len() - 2);
    let mut w = Word { out: vec![] };
    let mut i = 0;
    let soft = |x: char| "eièéìí".contains(x);
    while i < c.len() {
        let (p, x, n) = (if i > 0 { c[i - 1] } else { ' ' }, c[i], at(i + 1));
        // (an i that only makes the consonant before it soft)
        let mute = |k: usize| at(k) == 'i' && is_vowel(at(k + 1)) && long_i != Some(k);
        let mut took = 1;
        match x {
            'a' | 'à' => w.vowel("a", x == 'à'),
            'e' => w.vowel("e", false),
            'è' => w.vowel("ɛ", true),
            'é' => w.vowel("e", true),
            'o' => w.vowel("o", false),
            'ò' => w.vowel("ɔ", true),
            'ó' => w.vowel("o", true),
            'ì' | 'í' => w.vowel("i", true),
            'ù' | 'ú' => w.vowel("u", true),
            'i' if long_i == Some(i) => w.vowel("i", true),
            // (gennaio, noia)
            'i' if is_vowel(p) && is_vowel(n) => w.put("j"),
            'i' | 'u' => {
                let (g, v) = if x == 'i' { ("j", "i") } else { ("w", "u") };
                if is_vowel(n) && n != x && !is_vowel(p) && !(x == 'u' && !"qgtbsclnrf ".contains(p)) {
                    w.put(g);
                } else if !(is_vowel(p) && !is_vowel(n) && w.glide(x)) {
                    w.vowel(v, false);
                }
            }
            'c' | 'g' => {
                let (hard, tender) = if x == 'c' { ("k", "ʧ") } else { ("ɡ", "ʤ") };
                if x == 'g' && n == 'n' { w.put("ɲ"); took = 2; }
                else if x == 'g' && n == 'l' && at(i + 2) == 'i' { w.put("ʎ"); took = if mute(i + 2) { 3 } else { 2 }; }
                else if n == x && soft(at(i + 2)) { w.put(if x == 'c' { "t" } else { "d" }); w.put(tender); took = if mute(i + 2) { 3 } else { 2 }; }
                else if soft(n) { w.put(tender); took = if mute(i + 1) { 2 } else { 1 }; }
                else { w.put(hard); took = if n == 'h' { 2 } else { 1 }; }
            }
            'q' => w.put("k"),
            'h' => {}
            's' if n == 'c' && soft(at(i + 2)) => { w.put("ʃ"); took = if mute(i + 2) { 3 } else { 2 }; }
            's' => w.put(if is_vowel(p) && is_vowel(n) || "bdglmnrv".contains(n) { "z" } else { "s" }),
            'z' if n == 'z' => { w.put("t"); w.put("ʦ"); took = 2; }
            'z' => w.put(if i == 0 { "ʣ" } else { "ʦ" }),
            'n' => w.put(if "gkq".contains(n) && at(i + 2) != 'n' && !(n == 'g' && soft(at(i + 2))) || n == 'c' && !soft(at(i + 2)) { "ŋ" } else if "bpm".contains(n) { "m" } else { "n" }),
            'j' => w.put("j"),
            'x' => w.put("ks"),
            'y' => w.vowel("i", false),
            c => w.put(&c.to_string()),
        }
        i += took;
    }
    let v = w.vowels().len();
    let third = v > 2 && (THIRD_WORDS.contains(&word) || THIRD.iter().any(|e| word.ends_with(e)) && !["amico", "amica", "nemico", "antico", "antica", "fatica", "formica", "pudico", "perdono", "abbandono", "colono"].contains(&word));
    // (vorrei, andrai: a falling diphthong at the end has it too)
    let last = c.last().is_some_and(|&l| !is_vowel(l)) || w.out.last().is_some_and(|l| l.vowel && ["I", "A", "ɛɪ", "oɪ", "Y"].contains(&l.s.as_str()));
    let s = if SMALL.contains(&word) { None } else { stress(&w, if third { 2 } else { !last as usize }) };
    // open where the spelling leads one to think so: ie, uo, a stress on the last but two, some endings
    if let Some(k) = s.filter(|&k| !w.out[k].accent) {
        let before = if k > 0 { w.out[k - 1].s.clone() } else { String::new() };
        let open = third || ["ente", "enti", "enza", "enze", "endo", "ello", "ella", "elli", "elle", "ero", "erra", "erto", "esto"].iter().any(|e| word.ends_with(e)) && !word.ends_with("mente") && !word.ends_with("quello") && !word.ends_with("questo");
        match w.out[k].s.as_str() {
            "e" if before == "j" || open => w.out[k].s = "ɛ".into(),
            "o" if before == "w" || third => w.out[k].s = "ɔ".into(),
            _ => {}
        }
    }
    w.stressed(s)
}

fn portuguese(word: &str) -> String {
    const SMALL: &[&str] = &["o", "a", "os", "as", "um", "de", "do", "da", "dos", "das", "em", "no", "na", "nos", "nas", "e", "que", "se", "por", "com", "ao", "à", "às", "aos", "me", "te", "lhe", "ou", "mas", "pelo", "pela", "para", "uma"];
    if word == "e" {
        return "i".into();
    }
    if let Some(end) = word.strip_prefix("muit").filter(|e| ["o", "a", "os", "as"].contains(e)) {
        return "mˈuɪ\u{303}t".to_owned() + if end.starts_with('o') { "ʊ" } else { "ɐ" } + if end.len() > 1 { "s" } else { "" };
    }
    let c: Vec<char> = word.chars().collect();
    let at = |i: usize| c.get(i).copied().unwrap_or(' ');
    let cons = |x: char| x.is_alphabetic() && !is_vowel(x) && x != 'h';
    let mut w = Word { out: vec![] };
    let mut i = 0;
    // which letter carries the stress, before the sounds: an e or o at the end of an unstressed syllable is said otherwise
    let bare: String = word.trim_end_matches('s').into();
    let ends_weak = bare.ends_with(['a', 'e', 'o']) || bare.ends_with("em") || bare.ends_with("am") || word.ends_with("ens");
    let marked = word.contains(['á', 'é', 'í', 'ó', 'ú', 'â', 'ê', 'ô']);
    while i < c.len() {
        let (p, x, n) = (if i > 0 { c[i - 1] } else { ' ' }, c[i], at(i + 1));
        let soft = "eiéêí".contains(n);
        // the vowel is the last one, weak, with nothing or an s behind it
        let end = (n == ' ' || n == 's' && at(i + 2) == ' ') && ends_weak && i > 0 && !w.vowels().is_empty();
        // a nasal behind the vowel, that belongs to it
        let nasal = "mn".contains(n) && (at(i + 2) == ' ' || cons(at(i + 2)) || n == 'n' && at(i + 2) == 's') && !(n == 'n' && at(i + 2) == 'h');
        let mut took = 1;
        // (t and d before the sound i)
        let i_next = "ií".contains(n) || n == 'e' && (at(i + 2) == ' ' || at(i + 2) == 's' && at(i + 3) == ' ') && !w.vowels().is_empty();
        match x {
            'ã' if n == 'o' => { w.vowel("ɐ\u{303}ʊ\u{303}", !marked); took = 2; }
            'ã' if n == 'e' => { w.vowel("ɐ\u{303}ɪ\u{303}", !marked); took = 2; }
            'õ' if n == 'e' => { w.vowel("o\u{303}ɪ\u{303}", !marked); took = 2; }
            'ã' => w.vowel("ɐ\u{303}", !marked),
            'õ' => w.vowel("o\u{303}", !marked),
            'a' | 'á' | 'â' | 'à' if nasal => {
                let last = at(i + 2) == ' ' && n == 'm';
                w.vowel(if last { "ɐ\u{303}ʊ\u{303}" } else { "ɐ\u{303}" }, "áâ".contains(x));
                took = 2;
            }
            'e' | 'é' | 'ê' if nasal => {
                let last = at(i + 2) == ' ' || n == 'n' && at(i + 2) == 's' && at(i + 3) == ' ';
                w.vowel(if last { "eɪ\u{303}" } else { "e\u{303}" }, x != 'e');
                took = 2;
            }
            'i' | 'í' if nasal => { w.vowel("i\u{303}", x == 'í'); took = 2; }
            'o' | 'ó' | 'ô' if nasal => { w.vowel("o\u{303}", x != 'o'); took = 2; }
            'u' | 'ú' if nasal => { w.vowel("u\u{303}", x == 'ú'); took = 2; }
            'a' => w.vowel(if end { "ɐ" } else { "a" }, false),
            'á' | 'à' => w.vowel("a", x == 'á'),
            'â' => w.vowel("ɐ", true),
            'e' => w.vowel(if end { "ɪ" } else { "e" }, false),
            'é' => w.vowel("ɛ", true),
            'ê' => w.vowel("e", true),
            'o' => w.vowel(if end { "ʊ" } else { "o" }, false),
            'ó' => w.vowel("ɔ", true),
            'ô' => w.vowel("o", true),
            'í' => w.vowel("i", true),
            'ú' => w.vowel("u", true),
            'i' | 'u' | 'ü' => {
                if x != 'i' && "qg".contains(p) && is_vowel(n) {
                    if x == 'ü' || !"eiéêí".contains(n) { w.put("w"); }
                } else if !(is_vowel(p) && w.glide(if x == 'i' { 'i' } else { 'u' })) {
                    w.vowel(if x == 'i' { "i" } else { "u" }, false);
                }
            }
            't' => w.put(if i_next { "ʧ" } else { "t" }),
            'd' => w.put(if i_next { "ʤ" } else { "d" }),
            'c' if n == 'h' => { w.put("ʃ"); took = 2; }
            'c' => w.put(if soft { "s" } else { "k" }),
            'ç' => w.put("s"),
            'g' => w.put(if soft { "ʒ" } else { "ɡ" }),
            'j' => w.put("ʒ"),
            'q' => w.put("k"),
            'h' => {}
            'l' if n == 'h' => { w.put("ʎ"); took = 2; }
            'n' if n == 'h' => { w.put("ɲ"); took = 2; }
            'l' if n == ' ' || cons(n) => {
                if !w.glide('u') { w.put("ʊ"); }
            }
            'r' if n == 'r' => { w.put("x"); took = 2; }
            'r' => w.put(if i == 0 || "nls".contains(p) { "x" } else { "ɾ" }),
            's' if n == 's' => { w.put("s"); took = 2; }
            's' if n == 'c' && "eiéêí".contains(at(i + 2)) => { w.put("s"); took = 2; }
            's' => w.put(if is_vowel(p) && is_vowel(n) || "bdgjlmnrvz".contains(n) { "z" } else { "s" }),
            'z' if n == 'z' => { w.put("ts"); took = 2; }
            'z' => w.put(if n == ' ' { "s" } else { "z" }),
            'x' => w.put(if n == ' ' || ["táxi", "táxis", "fixo", "fixa", "sexo", "tóxico", "tóxica", "anexo", "complexo", "complexa", "reflexo", "oxigênio"].contains(&word) { "ks" } else if cons(n) { "s" } else if i == 1 && p == 'e' { "z" } else { "ʃ" }),
            'w' => w.put("w"),
            'y' => w.vowel("i", false),
            c => w.put(&c.to_string()),
        }
        i += took;
    }
    let s = if SMALL.contains(&word) { None } else { stress(&w, ends_weak as usize) };
    w.stressed(s)
}

/// A whole number in words.
pub fn number(n: u64, lang: Lang) -> String {
    let small = |list: &[&'static str], k: u64| list[k as usize].to_owned();
    let join = |a: String, by: &str, b: u64| if b == 0 { a } else { a + by + &number(b, lang) };
    match lang {
        Lang::Spanish => match n {
            0..=29 => small(&["cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez", "once", "doce", "trece", "catorce", "quince", "dieciséis", "diecisiete", "dieciocho", "diecinueve", "veinte", "veintiuno", "veintidós", "veintitrés",
                "veinticuatro", "veinticinco", "veintiséis", "veintisiete", "veintiocho", "veintinueve"], n),
            30..=99 => join(small(&["treinta", "cuarenta", "cincuenta", "sesenta", "setenta", "ochenta", "noventa"], n / 10 - 3), " y ", n % 10),
            100 => "cien".into(),
            101..=999 => join(small(&["ciento", "doscientos", "trescientos", "cuatrocientos", "quinientos", "seiscientos", "setecientos", "ochocientos", "novecientos"], n / 100 - 1), " ", n % 100),
            1000..=1999 => join("mil".into(), " ", n % 1000),
            2000..=999_999 => join(number(n / 1000, lang) + " mil", " ", n % 1000),
            1_000_000..=1_999_999 => join("un millón".into(), " ", n % 1_000_000),
            _ => join(number(n / 1_000_000, lang) + " millones", " ", n % 1_000_000),
        },
        Lang::Italian => match n {
            0..=19 => small(&["zero", "uno", "due", "tre", "quattro", "cinque", "sei", "sette", "otto", "nove", "dieci", "undici", "dodici", "tredici", "quattordici", "quindici", "sedici", "diciassette", "diciotto", "diciannove"], n),
            20..=99 => {
                let t = small(&["venti", "trenta", "quaranta", "cinquanta", "sessanta", "settanta", "ottanta", "novanta"], n / 10 - 2);
                if matches!(n % 10, 1 | 8) { t[..t.len() - 1].to_owned() + &number(n % 10, lang) } else if n % 10 == 3 { t + "tré" } else { join(t, "", n % 10) }
            }
            100..=199 => join("cento".into(), " ", n % 100),
            200..=999 => join(number(n / 100, lang) + "cento", " ", n % 100),
            1000..=1999 => join("mille".into(), " ", n % 1000),
            2000..=999_999 => join(number(n / 1000, lang) + "mila", " ", n % 1000),
            1_000_000..=1_999_999 => join("un milione".into(), " ", n % 1_000_000),
            _ => join(number(n / 1_000_000, lang) + " milioni", " ", n % 1_000_000),
        },
        _ => match n {
            0..=19 => small(&["zero", "um", "dois", "três", "quatro", "cinco", "seis", "sete", "oito", "nove", "dez", "onze", "doze", "treze", "quatorze", "quinze", "dezesseis", "dezessete", "dezoito", "dezenove"], n),
            20..=99 => join(small(&["vinte", "trinta", "quarenta", "cinquenta", "sessenta", "setenta", "oitenta", "noventa"], n / 10 - 2), " e ", n % 10),
            100 => "cem".into(),
            101..=999 => join(small(&["cento", "duzentos", "trezentos", "quatrocentos", "quinhentos", "seiscentos", "setecentos", "oitocentos", "novecentos"], n / 100 - 1), " e ", n % 100),
            1000..=999_999 => {
                let (t, r) = (n / 1000, n % 1000);
                join(if t == 1 { "mil".into() } else { number(t, lang) + " mil" }, if r <= 100 || r % 100 == 0 { " e " } else { " " }, r)
            }
            1_000_000..=1_999_999 => join("um milhão".into(), " ", n % 1_000_000),
            _ => join(number(n / 1_000_000, lang) + " milhões", " ", n % 1_000_000),
        },
    }
}

/// Letters of other languages' as the nearest ones here; None: of another script.
fn nearest(c: char) -> Option<&'static str> {
    const LIKE: [(&str, &str); 16] = [("àáâäãåāăą", "a"), ("èéêëēęěė", "e"), ("ìíîïīıį", "i"), ("òóôöõøōő", "o"), ("ùúûüūůűų", "u"), ("çćč", "c"), ("ñńň", "n"), ("śšşș", "s"), ("źżž", "z"), ("ýÿ", "y"), ("ł", "l"), ("đďð", "d"), ("ğ", "g"), ("řŕ", "r"),
        ("ťţțþ", "t"), ("ªº", "")];
    match c {
        'ß' => return Some("ss"),
        'æ' => return Some("ae"),
        'œ' => return Some("oe"),
        _ => {}
    }
    LIKE.iter().find(|l| l.0.contains(c)).map(|l| l.1)
}

pub fn known(c: char) -> bool {
    c.is_ascii_alphabetic() || nearest(c).is_some()
}

/// A word in the letters its language has.
pub fn letters(w: &str, lang: Lang) -> String {
    let own = match lang {
        Lang::French => "àâäéèêëîïôöùûüçœæ",
        Lang::Spanish => "áéíóúüñ",
        Lang::Italian => "àèéìíòóùú",
        _ => "áéíóúâêôãõàüç",
    };
    let mut l = String::new();
    for c in w.chars() {
        if c.is_ascii_alphabetic() || own.contains(c) { l.push(c) } else { l += nearest(c).unwrap_or("") }
    }
    l
}

pub fn word(w: &str, lang: Lang) -> String {
    let l = letters(w, lang);
    match lang {
        Lang::Spanish => spanish(&l),
        Lang::Italian => italian(&l),
        _ => portuguese(&l),
    }
}
