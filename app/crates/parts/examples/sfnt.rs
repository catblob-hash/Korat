//! `sfnt IN OUT`: a font unpacked (WOFF, WOFF2), for tools that read none (`scripts/web-fonts.py`).

fn main() {
    let mut a = std::env::args().skip(1);
    let (from, to) = (a.next().expect("sfnt IN OUT"), a.next().expect("sfnt IN OUT"));
    let font = korat_parts::fonts::sfnt_bytes(&std::fs::read(&from).expect(&from)).expect("a font");
    std::fs::write(&to, font).expect(&to);
}
