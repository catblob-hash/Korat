//! A reply's text as its tokens come: what is new of it, in whole characters. The parts together are the text of all the tokens; of a character that is cut in
//! two by the reply's end (max_tokens) nothing is said.

#[derive(Default)]
pub struct Told {
    toks: Vec<u32>,
    len: usize,
}

impl Told {
    pub fn tokens(&self) -> &[u32] {
        &self.toks
    }

    /// What `new` tokens add; `decode`: the text of all there are.
    pub fn more(&mut self, new: impl IntoIterator<Item = u32>, decode: impl FnOnce(&[u32]) -> String) -> Option<String> {
        self.toks.extend(new);
        let text = decode(&self.toks);
        // (the bytes of a character still to be completed read as U+FFFD)
        let upto = text.trim_end_matches('\u{fffd}').len();
        if upto <= self.len || !text.is_char_boundary(self.len) {
            return None;
        }
        let d = text[self.len..upto].to_owned();
        self.len = upto;
        Some(d)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_character_cut_in_two_costs_nothing_else() {
        let text = "The answer — 42 看😀!";
        let bytes = |t: &[u32]| String::from_utf8_lossy(&t.iter().map(|b| *b as u8).collect::<Vec<_>>()).into_owned();
        for n in [1, 3, 7, 100] {
            let mut t = Told::default();
            let parts: Vec<String> = text.as_bytes().chunks(n).filter_map(|c| t.more(c.iter().map(|b| u32::from(*b)), bytes)).collect();
            assert_eq!((parts.concat().as_str(), t.tokens().len()), (text, text.len()), "{n}");
        }
        // max_tokens in the middle of the last letter: all before it is there, whatever came with it
        let cut = &"it is 42 看".as_bytes()[..11];
        let mut t = Told::default();
        assert_eq!(t.more(cut.iter().map(|b| u32::from(*b)), bytes).as_deref(), Some("it is 42 "));
        // (one the model wrote itself is part of the text once something follows)
        let mut t = Told::default();
        assert_eq!((t.more("a\u{fffd}".bytes().map(u32::from), bytes).as_deref(), t.more([98], bytes).as_deref()), (Some("a"), Some("\u{fffd}b")));
    }
}
