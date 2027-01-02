//! The parts of speech of English words, with the Penn tags spaCy gives misaki. Its network's weights are not ours to ship, so these
//! are rules, all written by hand: what a word can be (tagger_words.rs: lists, endings, what the dictionary has of it), and how well
//! two kinds follow each other. The best way through a sentence is taken (Viterbi), adverbs and pronouns between an auxiliary
//! and its verb looked through. What counts is the words that are said in two ways: "to record" and "a record".

use super::chars::{is_up, letter, space};
use super::lexicon::Lexicon;
use super::tagger_words::{self as known, may_be};
use std::sync::LazyLock;

/// Tags of punctuation, that is not a word whatever it is made of.
pub fn is_sign(tag: &str) -> bool {
    matches!(tag, "." | "," | "-LRB-" | "-RRB-" | "``" | "\"\"" | "''" | ":" | "$" | "#" | "NFP")
}

/// Kinds of words: finer than the tags where that tells more about the next one.
macro_rules! kinds {
    ($($k:ident $name:literal $tag:literal,)*) => {
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        pub enum Kind { $($k,)* }
        const KINDS: &[(Kind, &str, &str)] = &[$((Kind::$k, $name, $tag),)*];
    };
}

kinds! {
    Start "^" "",
    Dt "DT" "DT",
    Dp "DP" "DT", // this, that .. alone
    Prs "PRS" "PRP", // I, he, she, we, they
    Pro "PRO" "PRP", // me, him ..
    Poss "PP$" "PRP$",
    Jj "JJ" "JJ",
    Jjr "JJR" "JJR",
    Jjs "JJS" "JJS",
    Nn "NN" "NN",
    Nns "NNS" "NNS",
    Nnp "NNP" "NNP",
    Nnps "NNPS" "NNPS",
    Vb "VB" "VB",
    Vbp "VBP" "VBP",
    Vbz "VBZ" "VBZ",
    Vbd "VBD" "VBD",
    Vbn "VBN" "VBN",
    Vbg "VBG" "VBG",
    Be "BE" "VB",
    Bep "BEP" "VBP",
    Bez "BEZ" "VBZ",
    Bed "BED" "VBD",
    Ben "BEN" "VBN",
    Beg "BEG" "VBG",
    Hv "HV" "VB",
    Hvp "HVP" "VBP",
    Hvz "HVZ" "VBZ",
    Hvd "HVD" "VBD",
    Do "DO" "VB",
    Dop "DOP" "VBP",
    Doz "DOZ" "VBZ",
    Dod "DOD" "VBD",
    Md "MD" "MD",
    To "TO" "TO",
    In "IN" "IN",
    Ins "INS" "IN", // if, because, that ..: a clause follows
    Rb "RB" "RB",
    Rbr "RBR" "RBR",
    Rbs "RBS" "RBS",
    Rp "RP" "RP",
    Cc "CC" "CC",
    Cd "CD" "CD",
    Wdt "WDT" "WDT",
    Wp "WP" "WP",
    Wps "WP$" "WP$",
    Wrb "WRB" "WRB",
    Ex "EX" "EX",
    Pos "POS" "POS",
    Pdt "PDT" "PDT",
    Uh "UH" "UH",
    Comma "," ",",
    Stop "." ".",
    Colon ":" ":",
    Open "OQ" "``",
    Close "CQ" "''",
    Lrb "(" "-LRB-",
    Rrb ")" "-RRB-",
    Hyph "HYPH" "HYPH",
    Sym "SYM" "SYM",
    Dollar "$" "$",
    Hash "#" "#",
    Add "ADD" "ADD",
    Nfp "NFP" "NFP",
    Space "SP" "_SP",
}

impl Kind {
    pub fn named(name: &str) -> Kind {
        KINDS.iter().find(|k| k.1 == name).unwrap_or_else(|| panic!("no kind {name}")).0
    }

    fn tag(self) -> &'static str {
        KINDS[self as usize].2
    }

    /// The column of the table below that a kind is looked up in, as the second of two.
    fn second(self) -> Kind {
        use Kind::*;
        match self {
            Jjr | Jjs => Jj,
            Nnps => Nnp,
            Be | Hv | Do => Vb,
            Bep | Hvp | Dop => Vbp,
            Bez | Hvz | Doz => Vbz,
            Bed | Hvd | Dod => Vbd,
            Ben => Vbn,
            Beg => Vbg,
            Rbr | Rbs => Rb,
            Wps => Poss,
            Hash | Dollar => Dollar,
            k => k,
        }
    }
}

/// Which auxiliary an adverb or a pronoun stands behind ("did not really", "have you ever").
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Behind {
    Nothing,
    Modal,
    Have,
    Be,
    /// No auxiliary, but what the sentence is about: its verb may come.
    Subject,
    /// Of an "and": what stands in front of it.
    And(Kind),
}

/// How well a kind follows another: natural logarithms, by feeling; `*`: all that are not named.
const FOLLOWS: &str = "
^ DT-1.3 DP-2.4 PRS-1.6 PRO-6 PP$-3 JJ-3 NN-2.6 NNS-2.4 NNP-1.7 VB-3 VBP-5.5 VBZ-5.5 VBD-6 VBN-4.5 VBG-3.5 MD-4.6 TO-4 IN-2.2 INS-2.7 RB-2.4 CC-2.8 CD-3.3 WDT-4.5 WP-3 WRB-2.8 EX-3.8 UH-3 PDT-4.5 OQ-2.2 (-4 *-5
DT NN-0.65 NNS-2.2 JJ-1.5 NNP-2.1 CD-3.2 VBN-3.9 VBG-4.1 RB-3.9 OQ-4 $-4.6 .-5.5 IN-5.5 VBZ-7 VB-9 VBP-9 VBD-8 PRS-8 *-7
DP VBZ-1.1 VBD-1.9 MD-2.3 VBP-1.7 IN-2.3 .-2.2 ,-2.6 RB-3 CC-3.6 PRS-3.3 DT-4 TO-3.8 INS-3.5 WDT-3.5 WP-3.3 VBG-4.5 VBN-4.5 NN-7 NNS-7 JJ-6 *-5.5
PRS VBD-1.4 VBP-1.35 VBZ-1.6 MD-1.7 RB-2.3 VB-5.5 VBN-5.5 VBG-5.5 ,-3.6 .-3.6 IN-4.5 CC-4.5 *-6
PRS+m VB-0.4 RB-2 .-2.6 ,-4 IN-4 DT-4 VBP-7 VBD-8 VBZ-8 *-5
PRS+h VBN-0.6 RB-1.7 DT-2.2 TO-2.6 NN-3.5 JJ-3.5 .-3 VBD-7 *-5
PRS+b VBG-1.3 VBN-2.2 JJ-1.5 DT-1.9 RB-1.8 IN-2 TO-3.5 NN-4 .-3 VBD-8 *-5
PRO .-1.7 ,-2.4 IN-1.7 TO-2 RB-2.4 CC-3 DT-2.7 VB-3.2 JJ-3.5 NN-4.3 NNS-4.3 VBG-3.7 INS-3.2 WRB-3.7 WP-4 RP-2.7 VBD-4.8 VBZ-4.8 VBP-5 PP$-4 VBN-4.5 PRS-4.5 CD-4.5 *-5.5
PP$ NN-0.5 NNS-1.5 JJ-1.6 NNP-3.2 VBG-4 VBN-4.5 CD-3.8 RB-4.5 OQ-4.5 *-8
JJ NN-0.75 NNS-1.25 JJ-2.8 NNP-3.3 IN-2.5 .-2.3 ,-2.6 CC-2.9 TO-2.9 CD-4.2 INS-3.5 RB-4 VBG-4.6 VBN-5 VBZ-5 VBD-5.2 VBP-5.5 HYPH-4 DT-5 PRS-5 MD-5.5 CQ-3.5 VB-7 *-6
NN IN-1.5 .-1.9 ,-2.1 NN-2.1 NNS-2.8 VBZ-2.3 VBD-2.6 CC-2.7 MD-3.2 TO-2.9 POS-2.9 RB-3.2 VBN-3.4 VBG-3.8 WDT-3.2 WP-3.9 INS-3.2 PRS-3.8 VBP-5 VB-6.8 DT-4.3 JJ-4.3 CD-4 NNP-4 HYPH-3.5 :-3.6 CQ-3.2 (-3.8 )-3.8 WRB-4.3 RP-5.5 EX-6 *-6.5
NNS IN-1.5 .-1.8 ,-2.1 VBP-2.1 VBD-2.5 CC-2.5 MD-3 TO-3 RB-3 VBN-3.1 VBG-3.2 WDT-3.1 WP-3.4 INS-3.2 PRS-3.3 VBZ-5.3 VB-6.3 DT-4 JJ-4 NN-4.3 NNS-4.5 CD-4.5 NNP-4.6 POS-3.5 HYPH-4.5 :-3.6 CQ-3.2 (-3.8 )-3.8 WRB-4.2 *-6.5
NNP NNP-1.1 ,-2 .-2 VBD-2.4 VBZ-2.5 POS-2.6 CC-2.7 IN-2.3 NN-2.3 NNS-3.1 CD-3 MD-3.5 (-3.2 )-3.2 RB-3.8 VBP-4.6 VBN-4.3 VBG-4.5 TO-3.7 HYPH-3.3 JJ-4.2 WDT-4.5 WP-4 CQ-3.3 DT-5 PRS-4.5 VB-6.5 *-6
VB DT-1.5 IN-1.9 NN-2.6 NNS-2.6 JJ-2.6 PP$-2.6 PRO-2.2 TO-2.6 RB-2.4 RP-3 INS-2.6 VBN-4 VBG-3.3 NNP-2.9 CD-3.5 CC-3.4 .-2.4 ,-2.8 WP-3.5 WRB-3.4 PRS-3 OQ-3.5 VB-5 VBD-6.5 VBZ-6.5 VBP-6.5 DP-3.7 $-4.5 EX-5 PDT-4.5 MD-7 *-6.5
BE VBN-1.7 VBG-1.8 DT-1.6 JJ-1.5 RB-1.5 IN-2.2 NN-3 NNS-3.3 NNP-3.3 TO-3.1 PRS-2.6 PP$-3.3 CD-3.2 .-3 ,-3.6 INS-3.2 WP-3.4 WRB-3.5 VB-5.5 VBD-7 VBP-7.5 VBZ-8 DP-3.3 EX-3.7 OQ-4 *-6
HV VBN-0.9 DT-1.7 RB-1.6 TO-2 NN-3 NNS-2.8 JJ-2.8 PRS-3.4 PRO-3.4 CD-3 PP$-3.4 VBD-6.5 IN-3.6 .-3.8 VB-7 VBG-5 VBP-8 *-6
DO VB-2.2 RB-1 PRS-1.8 DT-2 NN-3 NNS-3 PRO-3 .-2.5 IN-3 ,-3.5 JJ-3.5 PP$-3.3 NNP-3.3 INS-4 DP-3 VBD-8 VBP-8 *-5.5
MD VB-0.35 RB-1.5 PRS-3 DT-5 NN-5.5 NNP-5 .-4.5 ,-4.5 VBP-9 VBD-9 VBZ-9 *-6
TO VB-0.2 DT-4 NN-4.6 NNS-4.6 NNP-4 PP$-4 CD-4 JJ-4.6 PRO-4 VBG-5 RB-2.7 WP-4.5 WDT-5 VBN-5 VBD-9 VBP-9 VBZ-9 .-4 ,-4.5 *-6
IN DT-1.05 NN-2 NNS-2.2 NNP-1.8 JJ-2.1 PP$-2.5 CD-2.5 PRO-2.5 PRS-5 VBG-2.7 IN-4 RB-3.7 WDT-3.8 WP-3.8 DP-2.8 $-3.8 VBN-4.8 WRB-4.5 OQ-4 VB-7 VBD-6.5 VBP-7 VBZ-6.5 TO-6 .-4.5 ,-4.5 INS-5 *-6
INS PRS-1.2 DT-1.3 NNP-2.2 NNS-2.1 NN-2.5 JJ-2.6 PP$-2.6 DP-2.7 EX-3 VBG-3.3 IN-3.4 RB-3.1 CD-3.6 VBN-3.7 TO-4.5 VBZ-4.5 VBD-4.5 VBP-4.5 VB-6 MD-5 PRO-6 WRB-4.5 WP-4.5 *-6
RB VBD-2.7 VBN-2.3 VBZ-3 VBP-3.1 VB-3.4 JJ-1.9 IN-2 RB-2.5 .-2 ,-2.1 DT-2.7 TO-3 VBG-3 CD-3.5 PRS-3 CC-3.7 INS-3 NN-4.2 NNS-4.2 NNP-4.4 PP$-4 MD-3.8 WRB-4.5 HYPH-4 *-5.5
RB+s VBD-1.5 VBP-1.6 VBZ-1.6 VBN-2.6 MD-3 JJ-3.6 IN-2.2 RB-2.4 .-2 ,-2 VB-5 DT-3 TO-3.2 VBG-3.6 CC-3.3 INS-3.2 CD-4 PRS-3.7 NN-5 NNS-5 NNP-4.8 *-5.5
RB+m VB-0.25 RB-2.2 .-3 ,-3.5 VBP-8 VBD-8 VBZ-8 DT-4 JJ-4.5 IN-4 NN-5.5 *-5.5
RB+h VBN-0.5 RB-2.3 TO-3 DT-2.6 VBD-6 NN-4 JJ-3.5 VB-8 *-5
RB+b VBN-1.6 VBG-2.1 JJ-1.2 DT-2 RB-2.2 IN-2.3 NN-3.7 NNS-4 TO-3 .-2.7 ,-3 VB-7 VBD-7 VBP-8 INS-3.7 *-5
RP DT-1.5 IN-1.7 .-2 ,-2.6 PP$-2.5 NN-2.9 NNS-2.9 TO-2.5 CC-3.2 RB-3 PRO-4 JJ-3.4 VBG-4 INS-3.5 NNP-3.5 WRB-4 VB-6 *-5.5
CC DT-2 NN-2.2 NNP-2.3 NNS-2.2 JJ-2.4 PRS-2.6 VBD-3.1 VB-3.1 VBP-3.6 VBZ-3.4 RB-2.7 VBG-3.3 VBN-3.4 IN-2.9 CD-3.4 PP$-3.2 TO-3.5 INS-3.3 MD-4 WRB-4 WP-4.3 PRO-4.5 EX-4.5 DP-4 *-5.5
CD NNS-1.2 NN-1.8 CD-2.2 IN-2.1 .-2 ,-2.1 JJ-3.1 CC-3.3 TO-3.3 NNP-3 HYPH-3 RB-4 )-3.2 SYM-4 VBD-4.5 VBZ-4.8 VBP-4.8 VB-7 VBN-4.5 VBG-5 *-5.5
WDT VBZ-1.4 VBD-1.5 VBP-1.7 MD-1.9 PRS-1.9 DT-2.3 NN-3 NNS-3 NNP-3 RB-2.9 JJ-3.7 VBN-5 VB-7 PP$-3.5 *-5.5
WP VBZ-1.5 VBP-1.9 VBD-1.6 MD-2.2 PRS-1.7 DT-2.5 RB-3 NN-3.8 NNS-3.8 TO-3.2 JJ-4 NNP-3.5 VB-7 .-3.5 *-5.5
WRB PRS-1.6 DT-1.7 TO-2.2 VBZ-2.4 VBP-2.4 VBD-2.3 MD-2.6 NNP-2.6 NNS-2.5 NN-3 JJ-2.4 RB-2.6 VBG-3.5 VBN-4 EX-4 .-3 ,-3.5 PP$-3 VB-5 *-5.5
EX VBZ-0.6 VBP-1.1 VBD-1.2 MD-2 RB-3.5 VB-5 *-6
POS NN-0.7 NNS-1.6 JJ-1.6 NNP-2.2 CD-3.5 VBG-4 VBN-4 RB-4 .-4 OQ-4.5 *-7
PDT DT-0.1 PP$-2.2 *-7
UH ,-0.7 .-1 UH-2.5 PRS-2.5 DT-3 NNP-3 :-3 *-4
, DT-2 NNP-2.1 CC-1.9 PRS-2.2 IN-2.2 INS-2.6 RB-2.3 VBG-2.6 WDT-2.6 NN-2.7 NNS-2.8 JJ-2.9 VBD-3 VBZ-3.3 VBN-3.1 CD-3.1 VBP-4 VB-3.8 MD-4.6 PP$-3.2 OQ-4 CQ-2.5 WP-3.2 WRB-3.2 TO-3.7 EX-4.2 UH-4 DP-3.7 *-5.5
: DT-1.9 NN-2.4 NNP-2 NNS-2.5 JJ-2.8 PRS-2.3 CD-2.7 VB-3.2 IN-2.6 INS-3.2 RB-2.8 CC-3 VBG-3.4 VBN-4 PP$-3.2 VBZ-4.5 VBD-4.5 VBP-5 OQ-3 DP-3.5 EX-4 *-5
OQ DT-1.7 PRS-1.8 NNP-1.9 NN-2.4 NNS-2.7 JJ-2.6 VB-3.2 VBG-3.4 VBN-3.8 IN-2.7 INS-3.2 RB-2.8 WP-3.2 WRB-3.2 UH-3.3 CC-3.5 DP-3 VBZ-4.8 VBD-5 VBP-5 PP$-3.2 TO-4 CD-3.8 EX-4 MD-4.5 *-5
CQ .-2 ,-2.2 IN-2 NN-2.5 NNS-3 VBZ-2.8 VBD-2.4 CC-2.6 PRS-2.6 DT-3 NNP-2.7 RB-3.2 JJ-3.7 MD-3.8 TO-3.5 VBP-4 INS-3.5 WDT-4 VBN-3.8 VBG-4 VB-5.5 *-5
( DT-2.2 NNP-1.7 NN-2.2 NNS-2.6 JJ-2.6 CD-2 IN-2.4 INS-3 RB-2.6 VBN-3.2 VBG-3.4 PRS-2.8 VB-3.6 WDT-3.5 WP-3.6 CC-3.6 *-5
) .-1.6 ,-1.9 IN-1.9 CC-2.7 VBZ-2.6 VBD-2.6 NN-3 NNS-3.4 VBP-3.6 MD-3.6 RB-3.4 DT-3 NNP-3 JJ-3.7 PRS-3.2 TO-3.7 VBN-3.8 VBG-4 WDT-4 VB-5 *-5
HYPH NN-1.4 JJ-2.1 NNP-2.4 VBN-2.2 CD-2.6 VBG-2.8 NNS-2.3 IN-3 RP-3 VB-4 DT-3.8 RB-3.2 CC-4 TO-3.6 VBD-6 VBP-7 VBZ-6 *-5.5
SYM CD-1 NN-2 NNP-2.5 NNS-3 JJ-3 VB-3.5 DT-3.5 VBG-4 *-4.5
$ CD-0.1 *-5
ADD .-1.5 ,-2 IN-2.2 CC-2.7 VBZ-3 *-3.5
NFP DT-2 PRS-2 NNP-2 NN-2.5 NNS-2.7 VB-3 JJ-3 IN-2.7 RB-2.7 *-4
";

struct Table(Vec<[f32; KINDS.len()]>);

const ROWS: usize = KINDS.len() + 7;

/// The row of a kind as the first of two.
fn row(k: Kind, behind: Behind) -> usize {
    use Kind::*;
    let offset = match behind {
        Behind::Modal => 0,
        Behind::Have => 1,
        Behind::Be => 2,
        Behind::Subject => 6,
        _ => 7,
    };
    match k {
        Rb | Rbr | Rbs if offset < 3 || offset == 6 => KINDS.len() + offset,
        Prs | Pro if offset < 3 => KINDS.len() + 3 + offset,
        Jjr | Jjs => Jj as usize,
        Nnps => Nnp as usize,
        Vbp | Vbz | Vbd | Vbn | Vbg => k as usize,
        Bep | Bez | Bed | Ben | Beg => Be as usize,
        Hvp | Hvz | Hvd => Hv as usize,
        Dop | Doz | Dod => Do as usize,
        Rbr | Rbs => Rb as usize,
        Wps => Poss as usize,
        Stop => Start as usize,
        Hash => Sym as usize,
        k => k as usize,
    }
}

static TABLE: LazyLock<Table> = LazyLock::new(|| {
    let mut t = vec![[-5.0f32; KINDS.len()]; ROWS];
    for line in FOLLOWS.lines().filter(|l| !l.is_empty()) {
        let mut parts = line.split(' ');
        let name = parts.next().expect("a name");
        let r = match name.split_once('+') {
            Some((k, b)) => row(Kind::named(k), match b { "m" => Behind::Modal, "h" => Behind::Have, "b" => Behind::Be, _ => Behind::Subject }),
            None => Kind::named(name) as usize,
        };
        let cells: Vec<(&str, f32)> = parts.map(known::weighed).collect();
        if let Some(rest) = cells.iter().find(|c| c.0 == "*") {
            t[r] = [rest.1; KINDS.len()];
        }
        for (k, w) in cells.iter().filter(|c| c.0 != "*") {
            t[r][Kind::named(k) as usize] = *w;
        }
    }
    // the forms of a verb go on much like each other; a participle less with an object, more with a preposition
    use Kind::*;
    for k in [Vbp, Vbz, Vbd, Vbn, Vbg] {
        t[k as usize] = t[Vb as usize];
    }
    let vbn = &mut t[Vbn as usize];
    for (k, w) in [(In, -1.2), (Dt, -2.7), (Pro, -4.0), (Nn, -2.6), (Nns, -2.7), (Stop, -1.9), (Comma, -2.4), (Vbn, -3.2), (Vbg, -3.8)] {
        vbn[k as usize] = w;
    }
    t[Vbd as usize][Vbn as usize] = -4.5;
    Table(t)
});

/// How well a kind follows; `mind`: what stands two before.
fn follows(a: Kind, behind: Behind, b: Kind) -> f32 {
    let w = TABLE.0[row(a, behind)][b.second() as usize];
    match behind {
        // (what an "and" joins is of one kind)
        Behind::And(k) if k == b.second() => w + 1.3,
        _ => w,
    }
}

fn carried(k: Kind, a: Kind, behind: Behind) -> Behind {
    use Kind::*;
    match k {
        Rb | Rbr | Rbs | Prs | Pro => match a {
            Md | To | Do | Dop | Doz | Dod if !(a == To && k == Pro) => Behind::Modal,
            Hv | Hvp | Hvz | Hvd => Behind::Have,
            Be | Bep | Bez | Bed | Ben | Beg => Behind::Be,
            Rb | Rbr | Rbs | Prs | Pro => match behind {
                Behind::And(_) => Behind::Nothing,
                Behind::Nothing if k != Prs && k != Pro && a == Prs => Behind::Subject,
                b => b,
            },
            Nn | Nns | Nnp | Nnps | Wp | Wdt if k != Prs && k != Pro => Behind::Subject,
            _ => Behind::Nothing,
        },
        Cc => Behind::And(a.second()),
        _ => Behind::Nothing,
    }
}

/// The tags of a sentence's tokens. `spaces`: whether one stands behind each.
pub fn tags(words: &[&str], spaces: &[bool]) -> Vec<&'static str> {
    let kinds = kinds(words, spaces);
    let mut out: Vec<&'static str> = kinds.iter().map(|k| k.tag()).collect();
    for (i, out) in out.iter_mut().enumerate() {
        if let Some(t) = known::settle(words, &kinds, i) {
            *out = t;
        }
    }
    out
}

pub use known::said_as;

#[derive(Clone, Copy)]
struct Step {
    kind: Kind,
    behind: Behind,
    score: f32,
    from: usize,
}

fn kinds(words: &[&str], spaces: &[bool]) -> Vec<Kind> {
    let lexicon = Lexicon::of(false);
    let sentence = Sentence::new(words, spaces);
    let mut ways: Vec<Vec<Step>> = Vec::with_capacity(words.len());
    let start = [Step { kind: Kind::Start, behind: Behind::Nothing, score: 0.0, from: 0 }];
    for i in 0..words.len() {
        let before: &[Step] = ways.last().map_or(&start, |w| w);
        let mut now: Vec<Step> = Vec::with_capacity(before.len() * 3);
        for (kind, weight) in candidates(&sentence, i, lexicon) {
            for (from, a) in before.iter().enumerate() {
                let behind = if kind == Kind::Space { a.behind } else { carried(kind, a.kind, a.behind) };
                // (spaces are not there)
                let (kind, w) = if kind == Kind::Space { (a.kind, 0.0) } else { (kind, weight + follows(a.kind, a.behind, kind)) };
                let score = a.score + w;
                match now.iter_mut().find(|s| s.kind == kind && s.behind == behind) {
                    Some(s) if s.score >= score => {}
                    Some(s) => (s.score, s.from) = (score, from),
                    None => now.push(Step { kind, behind, score, from }),
                }
            }
        }
        ways.push(now);
    }
    let mut out = vec![Kind::Space; words.len()];
    let Some(last) = ways.last() else { return out };
    let mut at = (0..last.len()).max_by(|&a, &b| last[a].score.total_cmp(&last[b].score)).unwrap_or(0);
    for i in (0..words.len()).rev() {
        let s = ways[i][at];
        out[i] = if words[i].chars().all(space) { Kind::Space } else { s.kind };
        at = s.from;
    }
    out
}

/// What is known of a sentence as a whole.
pub struct Sentence<'a> {
    pub words: &'a [&'a str],
    pub low: Vec<String>,
    spaces: &'a [bool],
    /// It begins a sentence, or what is quoted or listed.
    pub first: Vec<bool>,
    /// Nearly all of it is written in capitals.
    loud: bool,
    /// For a quotation mark that has no side: whether it opens.
    opens: Vec<bool>,
    /// A verb is still to come for a "did", "can" in front of its subject.
    pub asked: Vec<bool>,
}

impl<'a> Sentence<'a> {
    fn new(words: &'a [&'a str], spaces: &'a [bool]) -> Self {
        let low: Vec<String> = words.iter().map(|w| w.to_lowercase().replace('’', "'")).collect();
        let n = words.len();
        let (mut first, mut opens, mut asked) = (vec![false; n], vec![false; n], vec![false; n]);
        let (mut begin, mut open) = (true, [false; 2]);
        let mut ask = false;
        for i in 0..n {
            let w = words[i];
            first[i] = begin;
            asked[i] = ask;
            let glued = i > 0 && !spaces[i - 1];
            match w {
                "\"" | "'" => {
                    let k = (w == "'") as usize;
                    let before = if i > 0 { words[i - 1] } else { "" };
                    // (behind a space, or at the start and what opens: it opens)
                    opens[i] = !spaces[i] && (!glued || matches!(before, "(" | "[" | "“" | "‘" | "\"" | "—" | "-" | "/")) || (!glued && !open[k] && i + 1 < n);
                    if k == 0 && open[k] && glued {
                        opens[i] = false;
                    }
                    open[k] = opens[i];
                }
                _ => {}
            }
            if w.chars().any(letter) || w.chars().any(char::is_numeric) {
                begin = false;
            } else if w.chars().any(|c| ".!?:…•*".contains(c)) {
                begin = true;
            }
            // "did they", "why does the", "can the": the verb comes behind the subject
            let aux = matches!(low[i].as_str(), "do" | "does" | "did" | "can" | "could" | "will" | "would" | "should" | "may" | "might" | "must");
            let front = i == 0 || matches!(low[i - 1].as_str(), "," | "\"" | "“" | "-" | "and" | "but" | "so" | "or" | "how" | "why" | "when" | "where" | "what" | "who" | "which" | "nor" | "." | "?" | "!" | ":" | ";" | "(") || first[i];
            if aux && front {
                ask = true;
            } else if matches!(w, "." | "?" | "!" | ";" | ":" | ",") || (ask && known::is_base_only(&low[i])) {
                ask = false;
            }
        }
        let long: Vec<&&str> = words.iter().filter(|w| w.chars().filter(|&c| letter(c)).count() > 1).collect();
        let loud = long.len() > 1 && long.iter().filter(|w| is_up(w)).count() * 10 >= long.len() * 7;
        Sentence { words, low, spaces, first, loud, opens, asked }
    }

    fn glued(&self, i: usize) -> bool {
        i > 0 && !self.spaces[i - 1]
    }
}

fn sign(s: &Sentence, i: usize) -> Option<Kind> {
    use Kind::*;
    let w = s.words[i];
    let next = s.words.get(i + 1).copied().unwrap_or("");
    let before = if i > 0 { s.words[i - 1] } else { "" };
    let inside = s.glued(i) && !s.spaces[i] && i + 1 < s.words.len();
    let word = |w: &str| w.chars().any(|c| letter(c) || c.is_numeric());
    Some(match w {
        "." | "!" | "?" | "。" | "！" | "？" => Stop,
        "," | "，" | "、" => Comma,
        "(" | "[" | "{" => Lrb,
        ")" | "]" | "}" => Rrb,
        "“" | "‘" | "``" | "`" | "«" | "„" | "「" | "『" | "《" => Open,
        "’" | "'" if s.glued(i) && !s.opens[i] && (s.low[i - 1].ends_with(['s', 'z', 'x']) || (w == "'" && !s.words[..i].contains(&"'"))) => Pos,
        "”" | "’" | "''" | "»" | "」" | "』" | "》" => Close,
        "\"" | "'" => {
            if s.opens[i] {
                Open
            } else {
                Close
            }
        }
        "-" | "–" | "~" if inside && word(before) && word(next) => {
            if before.ends_with(|c: char| c.is_ascii_digit()) && next.starts_with(|c: char| c.is_ascii_digit()) {
                Sym
            } else {
                Hyph
            }
        }
        "-" if !s.spaces[i] && i + 1 < s.words.len() => Hyph,
        "/" => Sym,
        "$" | "£" | "€" | "¥" | "US$" | "C$" | "A$" => Dollar,
        "#" if next.starts_with(|c: char| c.is_ascii_digit()) || s.spaces[i] => Hash,
        "%" => Nn,
        "&" => Cc,
        "+" | "=" | "<" | ">" | "×" | "÷" | "±" | "≈" | "≤" | "≥" | "@" | "#" | "°" | "^" | "|" => Sym,
        _ if w.chars().all(space) => Space,
        _ if w.contains("..") || w.contains('…') || w.chars().all(|c| "-–—:;".contains(c)) => Colon,
        _ if w.chars().all(|c| "!?.".contains(c)) => Stop,
        _ if !word(w) => Nfp,
        _ => return None,
    })
}

/// What a word can be, and how likely it is that by itself.
fn candidates(s: &Sentence, i: usize, lexicon: &Lexicon) -> Vec<(Kind, f32)> {
    use Kind::*;
    if let Some(k) = sign(s, i) {
        return vec![(k, 0.0)];
    }
    let (w, low) = (s.words[i], s.low[i].as_str());
    if w.starts_with("http") || w.contains("www.") || w.contains("://") || (w.contains('@') && w.contains('.')) || (w.contains(".com") || w.contains(".org") || w.contains(".net")) {
        return vec![(Add, 0.0)];
    }
    let numeral = w.trim_start_matches(['-', '+']).starts_with(|c: char| c.is_ascii_digit()) || w.starts_with('.');
    if numeral && w.chars().any(|c| c.is_numeric()) {
        let end = w.trim_start_matches(|c: char| c.is_ascii_digit() || ",.:/-".contains(c));
        return match end {
            "" | "k" | "m" | "bn" | "K" | "M" => vec![(Cd, 0.0)],
            "st" | "nd" | "rd" | "th" => vec![(Jj, 0.0), (Nn, -1.0), (Rb, -3.0)],
            "s" | "'s" => vec![(Nns, 0.0)],
            _ => vec![(Cd, -1.0), (Nn, -1.0), (Jj, -2.0)],
        };
    }
    let capital = w.starts_with(|c: char| c.is_uppercase());
    let shout = w.chars().filter(|&c| letter(c)).count() > 1 && is_up(w);
    let mut all = may_be(low, lexicon);
    if s.asked[i] {
        // "did the club record it": the bare verb behind a subject
        if all.iter().any(|c| c.0 == Vb) && i > 0 && !matches!(s.low[i - 1].as_str(), "the" | "a" | "an" | "my" | "your" | "his" | "their" | "our" | "its" | "to") {
            all.iter_mut().filter(|c| c.0 == Vb).for_each(|c| c.1 += 3.2);
            all.iter_mut().filter(|c| matches!(c.0, Vbp | Vbd | Vbz)).for_each(|c| c.1 -= 2.0);
        }
    }
    if w == "I" {
        all = vec![(Prs, 0.0), (Nnp, -5.0), (Cd, -6.0)];
    } else if shout && !s.first[i] && !s.loud && matches!(low, "us" | "it" | "id" | "am" | "who" | "pa" | "la" | "ma") {
        all = vec![(Nnp, 0.0)];
    } else if shout && low.len() > 3 && lexicon.says(low) {
        // (a word that somebody raises his voice for, no letters to be spelled)
    } else if capital {
        let common = known::is_listed(low) || lexicon.has_small(low) || (low.ends_with('s') && lexicon.says(low));
        let name = if s.first[i] {
            if known::is_closed(low) {
                -7.0
            } else if common {
                -2.2
            } else {
                1.5
            }
        } else if shout && s.loud {
            -4.0
        } else if known::is_closed(low) {
            -2.5
        } else if known::is_open(low) {
            // (a title's word that is said in two ways: by its neighbours, as if it were written small)
            -1.0
        } else {
            2.5
        };
        let plural = low.ends_with('s') && !low.ends_with("ss") && low.len() > 3 && lexicon.has_name(&w[..w.len() - 1]);
        if !s.first[i] && !(shout && s.loud) && !known::is_closed(low) && !known::is_open(low) {
            all.iter_mut().for_each(|c| c.1 -= 2.0);
        }
        all.push((Nnp, name));
        if plural {
            all.push((Nnps, name - 0.7));
        }
    } else if w.chars().skip(1).any(char::is_uppercase) {
        all.push((Nnp, 1.0));
    }
    known::hint(s, i, &mut all);
    if low == "that" {
        known::that(s, i, &mut all);
    } else if low == "in" && known::goes_in(s, i) {
        all.iter_mut().filter(|c| c.0 == Rp).for_each(|c| c.1 += 5.0);
    }
    if low == "'s" || low == "’s" {
        // whose, or is: by what comes
        all = known::apostrophe_s(s, i);
    }
    all
}
