//! The packed tables (made by data/pack.py): columns of bytes behind zlib, and sorted words with something for each of them.

use std::io::Read;
use std::ops::Range;

/// The columns of a packed file.
pub fn unpack(mut file: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    while let Some((head, rest)) = file.split_first_chunk::<8>() {
        let [raw, packed] = [0, 4].map(|i| u32::from_le_bytes([head[i], head[i + 1], head[i + 2], head[i + 3]]) as usize);
        let (one, rest) = rest.split_at(packed);
        let mut column = Vec::with_capacity(raw);
        flate2::read::ZlibDecoder::new(one).read_to_end(&mut column).expect("a table that is packed with the program");
        assert_eq!(column.len(), raw);
        out.push(column);
        file = rest;
    }
    out
}

/// Numbers of four bytes.
pub fn numbers(column: &[u8]) -> Vec<u32> {
    column.as_chunks().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
}

/// Strings of bytes in one block.
#[derive(Default)]
pub struct Strings {
    bytes: Vec<u8>,
    ends: Vec<u32>,
}

impl Strings {
    /// From (letters shared with the one before, the rest + an end byte).
    pub fn front_coded(shared: &[u8], rest: &[u8], end: u8) -> Self {
        let mut s = Strings { bytes: Vec::with_capacity(rest.len() * 2), ends: Vec::with_capacity(shared.len()) };
        let mut start = 0;
        for (&n, tail) in shared.iter().zip(rest.split(|&b| b == end)) {
            let here = s.bytes.len();
            s.bytes.extend_from_within(start..start + n as usize);
            s.bytes.extend_from_slice(tail);
            s.ends.push(s.bytes.len() as u32);
            start = here;
        }
        s.bytes.shrink_to_fit();
        s
    }

    pub fn push(&mut self, one: &[u8]) {
        self.bytes.extend_from_slice(one);
        self.ends.push(self.bytes.len() as u32);
    }

    pub fn len(&self) -> usize {
        self.ends.len()
    }

    pub fn get(&self, i: usize) -> &[u8] {
        let from = if i == 0 { 0 } else { self.ends[i - 1] as usize };
        &self.bytes[from..self.ends[i] as usize]
    }

    /// The first one in `within` that `before` does not hold for (they are sorted).
    fn first(&self, within: Range<usize>, before: impl Fn(&[u8]) -> bool) -> usize {
        let (mut a, mut b) = (within.start, within.end);
        while a < b {
            let m = (a + b) / 2;
            if before(self.get(m)) {
                a = m + 1;
            } else {
                b = m;
            }
        }
        a
    }

    /// Where a word stands among the sorted ones.
    pub fn find(&self, word: &[u8]) -> Option<usize> {
        let i = self.first(0..self.len(), |w| w < word);
        (i < self.len() && self.get(i) == word).then_some(i)
    }

    /// Those of `within` that begin with `head`; `within` all begin with a part of it.
    pub fn beginning(&self, within: Range<usize>, head: &[u8]) -> Range<usize> {
        let a = self.first(within.clone(), |w| w < head);
        a..self.first(a..within.end, |w| w.starts_with(head))
    }
}
