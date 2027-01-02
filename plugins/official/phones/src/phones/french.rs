//! French from its spelling, by rules of our own (school grammar; nothing of espeak-ng, whose phonemes Kokoro's French voice was taught with): letters to sounds, what is silent at the end of a word, common words that go
//! their own way, the consonants that sound again in front of a vowel (les amis). What spelling alone does not say is guessed from the word before: `-ent` of verbs and of nouns.

/// Common words no rule gives. (with their stress; without a mark: said along with their neighbours)
const WORDS: &[(&str, &str)] = &[
    ("le", "lə"), ("la", "la"), ("les", "le"), ("de", "də"), ("du", "dy"), ("des", "de"), ("un", "œ̃"), ("une", "yn"), ("et", "e"), ("à", "a"), ("au", "o"), ("aux", "o"), ("en", "ɑ̃"), ("dans", "dɑ̃"), ("sur", "syʁ"), ("sous", "su"), ("par", "paʁ"),
    ("pour", "puʁ"), ("avec", "avɛk"), ("sans", "sɑ̃"), ("que", "kə"), ("qui", "ki"), ("ne", "nə"), ("se", "sə"), ("me", "mə"), ("te", "tə"), ("ce", "sə"), ("je", "ʒə"), ("tu", "ty"), ("il", "il"), ("elle", "ɛl"), ("on", "ɔ̃"), ("nous", "nu"),
    ("vous", "vu"), ("ils", "il"), ("elles", "ɛl"), ("mon", "mɔ̃"), ("ton", "tɔ̃"), ("son", "sɔ̃"), ("ma", "ma"), ("ta", "ta"), ("sa", "sa"), ("mes", "me"), ("tes", "te"), ("ses", "se"), ("ces", "se"), ("nos", "no"), ("vos", "vo"), ("leur", "lœʁ"),
    ("leurs", "lœʁ"), ("est", "ɛ"), ("es", "ɛ"), ("ou", "u"), ("si", "si"), ("y", "i"), ("a", "a"), ("as", "a"), ("ai", "e"), ("sont", "sɔ̃"), ("ont", "ɔ̃"), ("cet", "sɛt"), ("cette", "sɛt"), ("mais", "mɛ"), ("donc", "dˈɔ̃k"), ("chez", "ʃe"),
    ("eu", "ˈy"), ("eus", "ˈy"), ("eut", "ˈy"), ("femme", "fˈam"), ("femmes", "fˈam"), ("monsieur", "məsjˈø"), ("messieurs", "mesjˈø"), ("ville", "vˈil"), ("villes", "vˈil"), ("mille", "mˈil"), ("village", "vilˈaʒ"), ("villages", "vilˈaʒ"),
    ("tranquille", "tʁɑ̃kˈil"), ("million", "miljˈɔ̃"), ("millions", "miljˈɔ̃"), ("milliard", "miljˈaʁ"), ("milliards", "miljˈaʁ"), ("milieu", "miljˈø"), ("fils", "fˈis"), ("sens", "sˈɑ̃s"), ("os", "ˈɔs"), ("ours", "ˈuʁs"), ("mars", "mˈaʁs"),
    ("six", "sˈis"), ("dix", "dˈis"), ("huit", "ɥˈit"), ("sept", "sˈɛt"), ("neuf", "nˈœf"), ("cinq", "sˈɛ̃k"), ("vingt", "vˈɛ̃"), ("vingts", "vˈɛ̃"), ("hier", "jˈɛʁ"), ("mer", "mˈɛʁ"), ("fer", "fˈɛʁ"), ("cher", "ʃˈɛʁ"), ("hiver", "ivˈɛʁ"),
    ("amer", "amˈɛʁ"), ("enfer", "ɑ̃fˈɛʁ"), ("ver", "vˈɛʁ"), ("fier", "fjˈɛʁ"), ("second", "səɡˈɔ̃"), ("seconde", "səɡˈɔ̃d"), ("secondes", "səɡˈɔ̃d"), ("oignon", "ɔɲˈɔ̃"), ("oignons", "ɔɲˈɔ̃"), ("pays", "peˈi"), ("paysage", "peizˈaʒ"),
    ("paysan", "peizˈɑ̃"), ("août", "ˈut"), ("aujourd", "oʒuʁd"), ("hui", "ɥˈi"), ("net", "nˈɛt"), ("brut", "bʁˈyt"), ("but", "bˈyt"), ("sud", "sˈyd"), ("ouest", "wˈɛst"), ("stop", "stˈɔp"), ("cap", "kˈap"), ("gaz", "ɡˈaz"), ("bus", "bˈys"),
    ("tennis", "tenˈis"), ("oui", "wˈi"), ("deuxième", "døzjˈɛm"), ("sixième", "sizjˈɛm"), ("dixième", "dizjˈɛm"), ("examen", "ɛɡzamˈɛ̃"), ("parfum", "paʁfˈœ̃"), ("automne", "otˈɔn"), ("faisait", "fəzˈɛ"), ("faisant", "fəzˈɑ̃"),
    ("faisons", "fəzˈɔ̃"), ("aspect", "aspˈɛ"), ("respect", "ʁɛspˈɛ"), ("suspect", "syspˈɛ"), ("instinct", "ɛ̃stˈɛ̃"), ("distinct", "distˈɛ̃"), ("wagon", "vaɡˈɔ̃"), ("week", "wˈik"), ("clef", "klˈe"), ("nerf", "nˈɛʁ"), ("œufs", "ˈø"),
    ("bœufs", "bˈø"), ("chœur", "kˈœʁ"), ("écho", "ekˈo"), ("orchestre", "ɔʁkˈɛstʁ"), ("chaos", "kaˈo"), ("fusil", "fyzˈi"), ("outil", "utˈi"), ("outils", "utˈi"), ("gentil", "ʒɑ̃tˈi"), ("persil", "pɛʁsˈi"), ("sourcil", "suʁsˈi"), ("tabac", "tabˈa"),
    ("estomac", "ɛstɔmˈa"), ("dessous", "dəsˈu"), ("dessus", "dəsˈy"), ("jus", "ʒˈy"), ("plus", "plˈy"), ("moins", "mwˈɛ̃"), ("album", "albˈɔm"), ("maximum", "maksimˈɔm"), ("minimum", "minimˈɔm"), ("solennel", "sɔlanˈɛl"), ("cent", "sˈɑ̃"),
    ("cents", "sˈɑ̃"), ("dent", "dˈɑ̃"), ("dents", "dˈɑ̃"), ("lent", "lˈɑ̃"), ("vent", "vˈɑ̃"), ("vents", "vˈɑ̃"), ("gens", "ʒˈɑ̃"), ("poêle", "pwˈal"), ("moelle", "mwˈal"), ("zoo", "zˈo"), ("alcool", "alkˈɔl"), ("aiguille", "eɡɥˈij"), ("t", "t"),
    ("c", "s"), ("qu", "k"), ("gars", "ɡˈa"), ("tiers", "tjˈɛʁ"), ("longtemps", "lɔ̃tˈɑ̃"), ("cuiller", "kɥijˈɛʁ"), ("dessert", "desˈɛʁ"), ("desserts", "desˈɛʁ"), ("dessin", "desˈɛ̃"), ("dessins", "desˈɛ̃"), ("dessiner", "desinˈe"), ("patient", "pasjˈɑ̃"), ("patients", "pasjˈɑ̃"), ("impatient", "ɛ̃pasjˈɑ̃"),
    ("quotient", "kɔsjˈɑ̃"), ("soixante", "swasˈɑ̃t"), ("club", "klˈœb"), ("quoi", "kwˈa"), ("présent", "pʁezˈɑ̃"), ("absent", "apsˈɑ̃"), ("souvent", "suvˈɑ̃"), ("argent", "aʁʒˈɑ̃"), ("quand", "kɑ̃"),
];

/// Verbs of a third person whose -ent is silent whatever stands before them.
const VERBS: &[&str] = &["peuvent", "veulent", "doivent", "prennent", "comprennent", "apprennent", "viennent", "deviennent", "reviennent", "tiennent", "disent", "savent", "parlent", "mangent", "aiment", "restent", "semblent", "existent", "vivent", "travaillent",
    "pensent", "habitent", "jouent", "trouvent", "passent", "arrivent", "commencent", "donnent", "demandent", "montrent", "portent", "représentent", "constituent", "permettent", "mettent", "suivent", "servent", "partent", "sortent", "dorment", "lisent",
    "écrivent", "boivent", "reçoivent", "perdent", "attendent", "entendent", "rendent", "regardent", "écoutent", "cherchent", "utilisent", "marchent", "tombent", "rentrent", "chantent", "dansent"];

/// An h that keeps its distance, and other beginnings nothing is tied to.
const APART: &[&str] = &["haut", "héros", "hach", "hain", "haï", "hall", "halt", "hamac", "hameau", "hanch", "handi", "hangar", "hant", "harcel", "hardi", "haricot", "harnais", "harp", "hasard", "hât", "hauss", "hérisson", "hibou", "hideu", "hiérarch", "hockey", "holland",
    "homard", "hongr", "hont", "hors", "houss", "huit", "hurl", "onz", "oui", "yaourt", "yacht", "week"];

/// What sounds again in front of a vowel, behind these words alone.
const TIES: &[(&str, &str)] = &[("les", "z"), ("des", "z"), ("mes", "z"), ("tes", "z"), ("ses", "z"), ("ces", "z"), ("nos", "z"), ("vos", "z"), ("leurs", "z"), ("nous", "z"), ("vous", "z"), ("ils", "z"), ("elles", "z"), ("aux", "z"), ("un", "n"), ("mon", "n"),
    ("ton", "n"), ("son", "n"), ("on", "n"), ("en", "n"), ("aucun", "n"), ("bien", "n"), ("deux", "z"), ("trois", "z"), ("dans", "z"), ("sans", "z"), ("sous", "z"), ("chez", "z"), ("très", "z"), ("est", "t"), ("sont", "t"), ("ont", "t"), ("quand", "t"),
    ("grand", "t"), ("petit", "t"), ("cet", ""), ("plus", "z"), ("quelques", "z"), ("plusieurs", "z"), ("autres", "z")];

fn vowel(c: char) -> bool {
    "aàâäeéèêëiîïoôöuùûüyœæ".contains(c)
}

fn front(c: char) -> bool {
    "eéèêëiîïyœ".contains(c)
}

struct Sounds {
    out: Vec<(String, bool)>,
}

impl Sounds {
    fn put(&mut self, s: &str) {
        self.out.push((s.into(), false));
    }
    fn vowel(&mut self, s: &str) {
        self.out.push((s.into(), true));
    }
    fn vowels(&self) -> usize {
        self.out.iter().filter(|s| s.1).count()
    }
}

/// `before`, `after`: the words beside it in the same phrase ("" none).
pub fn word(w: &str, before: &str, after: &str) -> String {
    let first = after.chars().next().unwrap_or(' ');
    let open = (vowel(first) && first != 'y' || first == 'h' || after == "y") && !APART.iter().any(|a| after.starts_with(a));
    let tie = if open { TIES.iter().find(|t| t.0 == w).map_or("", |t| t.1) } else { "" };
    let said = WORDS.iter().find(|x| x.0 == w).map(|x| x.1.replace('̃', "\u{303}")).unwrap_or_else(|| spelled(w, before));
    said + tie
}

fn spelled(w: &str, before: &str) -> String {
    // (œ is often written in two)
    let mut c: Vec<char> = w.replace("oeu", "œu").replace("oeil", "œil").chars().collect();
    let ends = |c: &[char], e: &str| c.len() >= e.chars().count() && c[c.len() - e.chars().count()..].iter().copied().eq(e.chars());
    // (behind a word of many, one with -ent and no s of its own is a verb: les parents discutent)
    const NOT_MANY: &[&str] = &["très", "plus", "moins", "dans", "sans", "sous", "pas", "temps", "toujours", "jamais", "puis", "mais", "vers", "alors", "après", "depuis", "assez", "deux", "chez", "dès", "suis", "es", "as", "vous", "nous", "fois", "trois", "six", "dix", "plutôt"];
    let many = before.chars().count() > 2 && before.ends_with(['s', 'x']) && !NOT_MANY.contains(&before) && !ends(&w.chars().collect::<Vec<_>>(), "ment");
    // ---- the end: which letters are silent
    let verb = ends(&c, "ent") && c.len() > 4
        && (["ils", "elles", "qui", "ne", "n", "se", "s"].contains(&before) && !ends(&c, "ment") || many || VERBS.contains(&w) || ["aient", "oient", "èrent", "issent", "ssent", "ttent", "nnent"].iter().any(|e| ends(&c, e)));
    if verb {
        c.truncate(c.len() - if ends(&c, "aient") || ends(&c, "oient") { 3 } else { 2 });
    } else if ends(&c, "s") && c.len() > 2 && !ends(&c, "ss") && !(ends(&c, "us") && !ends(&c, "ous") && c.iter().filter(|&&x| vowel(x)).count() > 1) && !ends(&c, "is") {
        c.pop();
    }
    // (the last letter was cut off or is an e that says nothing: the consonant before it sounds)
    let mute = c.last() == Some(&'e') && c.len() > 2 && c[..c.len() - 1].iter().any(|&x| vowel(x) && x != 'y' || x == 'y');
    let mut last = ' ';
    if mute {
        c.pop();
    } else if ends(&c, "er") && c.iter().filter(|&&x| vowel(x)).count() > 1 {
        c.truncate(c.len() - 2);
        c.push('é');
    } else if ends(&c, "ez") || ends(&c, "ed") {
        c.truncate(c.len() - 2);
        c.push('é');
    } else if ends(&c, "ct") || ends(&c, "pt") && !ends(&c, "mpt") || ends(&c, "ex") || ends(&c, "ax") || ends(&c, "st") && !ends(&c, "ist") {
    } else {
        // (ds, ts, gt, mps ..)
        for _ in 0..2 {
            let n = c.len();
            if n < 2 {
                break;
            }
            let (p, l) = (c[n - 2], c[n - 1]);
            let silent = match l {
                't' | 'd' | 'x' | 'z' | 'p' => true,
                's' => !(p == 'u' && n > 3 && c[n - 3] != 'o'),
                'g' => p == 'n' || p == 'r',
                'b' => p == 'm',
                'c' => p == 'n',
                _ => false,
            };
            if !silent {
                break;
            }
            last = l;
            c.pop();
        }
    }
    let n = c.len();
    let at = |i: usize| c.get(i).copied().unwrap_or(' ');
    // a consonant that sounds stands at i
    let sounds = |i: usize| i < n && !vowel(at(i)) && at(i) != 'h';
    // the syllable of the vowel before i is closed: two consonants, none of them l or r at the end of a group, or the last ones of the word
    let closed = |i: usize| {
        let (a, b) = (at(i), at(i + 1));
        sounds(i) && (i + 1 >= n || sounds(i + 1) && !("lr".contains(b) && "bcdfgkptv".contains(a)) && !matches!((a, b), ('c' | 'p' | 't', 'h') | ('g', 'n')) || a == 'x' || a == 'c' && b == 'h' && "rln".contains(at(i + 2)) && at(i + 2) != ' ')
    };
    let mut o = Sounds { out: vec![] };
    let mut i = 0;
    while i < n {
        let (p, x, y, z) = (if i > 0 { c[i - 1] } else { ' ' }, c[i], at(i + 1), at(i + 2));
        let is = |s: &str| s.chars().enumerate().all(|(k, q)| at(i + k) == q);
        // an n or m at k that makes the vowel before it nasal
        let nasal = |k: usize| "nm".contains(at(k)) && at(k) != ' ' && !vowel(at(k + 1)) && at(k + 1) != at(k) && !(at(k) == 'm' && at(k + 1) == 'n') && !(at(k) == 'n' && at(k + 1) == 'm') && at(k + 1) != 'h' && !(k + 1 >= n && mute);
        let mut took = 1;
        match x {
            'e' if is("eau") => { o.vowel("o"); took = 3; }
            'a' if y == 'u' || y == 'û' => { o.vowel(if at(i + 2) == 'r' { "ɔ" } else { "o" }); took = 2; }
            'a' | 'e' if (y == 'i' || y == 'î') && nasal(i + 2) => { o.vowel("ɛ\u{303}"); took = 3; }
            'a' if is("aill") || is("ail") && i + 3 >= n => { o.vowel("a"); o.put("j"); took = if is("aill") { 4 } else { 3 }; }
            'e' if is("eill") || is("eil") && i + 3 >= n => { o.vowel("ɛ"); o.put("j"); took = if is("eill") { 4 } else { 3 }; }
            'a' | 'e' if y == 'i' || y == 'î' => { o.vowel(if i + 2 >= n && !mute && x == 'a' && p == 'r' && last == ' ' { "e" } else { "ɛ" }); took = 2; }
            'a' | 'e' if y == 'y' && !vowel(z) => { o.vowel("ɛ"); took = 2; }
            'a' if y == 'y' => { o.vowel("ɛ"); o.put("j"); took = 2; }
            'a' | 'â' if nasal(i + 1) => { o.vowel("ɑ\u{303}"); took = 2; }
            'a' | 'à' | 'â' | 'ä' => o.vowel("a"),
            'æ' => o.vowel("e"),
            'u' if is("ueil") && "cg".contains(p) => { o.vowel("œ"); o.put("j"); took = if is("ueill") { 5 } else { 4 }; }
            'e' | 'œ' if is("euil") || is("œil") => { o.vowel("œ"); o.put("j"); took = if x == 'œ' { 3 } else { 4 } + (at(i + if x == 'œ' { 3 } else { 4 }) == 'l') as usize; }
            'e' | 'œ' if y == 'u' || y == 'û' => {
                let k = i + 2;
                let r = sounds(k) && "rfvlbpn".contains(at(k)) && (k + 1 >= n || !vowel(at(k + 1)));
                o.vowel(if r { "œ" } else { "ø" });
                took = 2;
            }
            'œ' => o.vowel(if closed(i + 1) { "œ" } else { "e" }),
            'e' if i == 0 && (is("emm") || is("ennu")) => { o.vowel("ɑ\u{303}"); o.put(if y == 'm' { "m" } else { "n" }); took = 3; }
            'e' if nasal(i + 1) => {
                // (chien, européen; vient, contient)
                let e = if i + 2 >= n && ("ié".contains(p) && last != 't' || p == 'i' && i > 1 && "vt".contains(c[i - 2])) { "ɛ\u{303}" } else { "ɑ\u{303}" };
                o.vowel(e);
                took = 2;
            }
            'e' if i + 1 >= n && last == 't' => o.vowel("ɛ"),
            'e' if i + 1 >= n && last != ' ' => o.vowel("e"),
            'e' if i + 1 >= n => {
                if o.vowels() == 0 { o.vowel("ə") }
            }
            // (geai, mangeons)
            'e' if p == 'g' && "aoâô".contains(y) => {}
            'e' if y == 's' && z == 's' && i == 1 && "rd".contains(p) => o.vowel("ə"),
            'e' if closed(i + 1) => o.vowel("ɛ"),
            'e' if vowel(y) => {}
            'e' => {
                // falls between two single consonants, but in the first syllable
                let k = o.out.len();
                if !(o.vowels() > 0 && k >= 2 && (o.out[k - 1].1 || o.out[k - 2].1)) { o.vowel("ə") }
            }
            'é' => o.vowel("e"),
            'è' | 'ê' | 'ë' => o.vowel("ɛ"),
            'i' | 'î' | 'y' if nasal(i + 1) => { o.vowel("ɛ\u{303}"); took = 2; }
            'i' if is("ill") && i > 0 && (!vowel(p) || p == 'u' && i > 1 && "qg".contains(c[i - 2])) => { o.vowel("i"); o.put("j"); took = 3; }
            'y' if vowel(p) && vowel(y) => o.put("j"),
            'i' | 'ï' | 'y' if vowel(y) => {
                let group = i > 1 && "lr".contains(p) && !vowel(c[i - 2]) && c[i - 2] != p;
                if group { o.vowel("i") }
                o.put("j");
            }
            'i' | 'î' | 'ï' | 'y' => o.vowel("i"),
            'o' if is("oin") && nasal(i + 2) => { o.put("w"); o.vowel("ɛ\u{303}"); took = 3; }
            'o' if y == 'i' || y == 'î' => { o.put("w"); o.vowel("a"); took = 2; }
            'o' if y == 'y' => { o.put("w"); o.vowel("a"); if vowel(z) { o.put("j") } took = 2; }
            'o' if "uùû".contains(y) => {
                if is("ouill") { o.vowel("u"); o.put("j"); took = 5; }
                else if vowel(z) && z != ' ' { o.put("w"); took = 2; }
                else { o.vowel("u"); took = 2; }
            }
            'o' if nasal(i + 1) => { o.vowel("ɔ\u{303}"); took = 2; }
            'o' => o.vowel(if sounds(i + 1) && !(at(i + 1) == 's' && (vowel(at(i + 2)) || i + 2 >= n && mute)) { "ɔ" } else { "o" }),
            'ô' | 'ö' => o.vowel("o"),
            'u' if nasal(i + 1) => { o.vowel("œ\u{303}"); took = 2; }
            'u' if vowel(y) && y != ' ' => o.put("ɥ"),
            'u' | 'ù' | 'û' | 'ü' => o.vowel("y"),
            'c' if y == 'h' => { o.put(if "rln".contains(z) && z != ' ' || p == 'y' { "k" } else { "ʃ" }); took = 2; }
            'c' if y == 'c' && front(z) => { o.put("k"); o.put("s"); took = 2; }
            'c' => {
                o.put(if front(y) || y == ' ' && mute { "s" } else { "k" });
                took = if y == 'c' || y == 'k' { 2 } else if y == 'q' { 3 } else { 1 };
            }
            'ç' => o.put("s"),
            'g' if y == 'n' => { o.put("ɲ"); took = 2; }
            'g' if y == 'u' && (front(z) || z == ' ' && mute) => { o.put("ɡ"); took = 2; }
            'g' if front(y) || y == ' ' && mute => o.put("ʒ"),
            'g' => { o.put("ɡ"); took = if y == 'g' { 2 } else { 1 }; }
            'h' => {}
            'j' => o.put("ʒ"),
            'p' if y == 'h' => { o.put("f"); took = 2; }
            'p' if "mt".contains(y) && p == 'm' => {}
            'q' => { o.put("k"); took = if y == 'u' { 2 } else { 1 }; }
            'r' => { o.put("ʁ"); took = if y == 'r' { 2 } else { 1 }; }
            's' if y == 's' => { o.put("s"); took = 2; }
            's' if is("sch") => { o.put("ʃ"); took = 3; }
            's' if y == 'c' && front(z) => { o.put("s"); took = 2; }
            's' => o.put(if vowel(p) && (vowel(y) || y == ' ' && mute) { "z" } else { "s" }),
            't' if y == 'h' => { o.put("t"); took = 2; }
            // (-tion, -tiel, -tieux, -tial, -tience; -cratie)
            't' if y == 'i' && p != 's' && p != 'x' && (["on", "el", "eu", "al", "aux", "en", "aire"].iter().any(|e| e.chars().enumerate().all(|(k, q)| at(i + 2 + k) == q)) && !(is("tien") && i + 4 >= n) || p == 'a' && i + 2 >= n && mute && i > 2 && c[i - 2] == 'r') => o.put("s"),
            'x' if i == 1 && p == 'e' && (vowel(y) || y == 'h') => { o.put("ɡ"); o.put("z"); }
            'x' => { o.put("k"); if !(y == 'c' && front(z)) { o.put("s") } }
            'w' => o.put("w"),
            _ => { o.put(&x.to_string()); took = if y == x { 2 } else { 1 }; }
        }
        i += took;
    }
    let stress = o.out.iter().rposition(|s| s.1 && s.0 != "ə").or(o.out.iter().rposition(|s| s.1));
    o.out.iter().enumerate().flat_map(|(i, s)| [if Some(i) == stress { "ˈ" } else { "" }, s.0.as_str()]).collect()
}

pub fn number(n: u64) -> String {
    const SMALL: [&str; 17] = ["zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix", "onze", "douze", "treize", "quatorze", "quinze", "seize"];
    const TENS: [&str; 5] = ["vingt", "trente", "quarante", "cinquante", "soixante"];
    let join = |a: String, b: u64| if b == 0 { a } else { a + " " + &number(b) };
    match n {
        0..=16 => SMALL[n as usize].into(),
        17..=19 => format!("dix {}", SMALL[n as usize - 10]),
        20..=79 => {
            let t = (n / 10).min(6);
            let (name, rest) = (TENS[t as usize - 2].to_owned(), n - 10 * t);
            if rest == 1 || rest == 11 { name + " et " + &number(rest) } else { join(name, rest) }
        }
        80..=99 => join("quatre vingt".into(), n - 80),
        100..=199 => join("cent".into(), n - 100),
        200..=999 => join(number(n / 100) + " cent", n % 100),
        1000..=1999 => join("mille".into(), n - 1000),
        2000..=999_999 => join(number(n / 1000) + " mille", n % 1000),
        1_000_000..=1_999_999 => join("un million".into(), n % 1_000_000),
        _ => join(number(n / 1_000_000) + " millions", n % 1_000_000),
    }
}
