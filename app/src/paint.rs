//! A mask being painted over a picture: strokes of a round brush, straight ones, the whole of it at once, and the way back. Its pixels are
//! the picture's own (as many of them as are kept, `pics::FULL`), and it is shown as a live texture in a colour that stands out from that
//! picture.

use std::cell::Cell;

use fluent::ImageId;

use crate::imgops::{self, Dirty};
use crate::pics::{self, Pic};

/// How far back it goes, in steps and in runs of one value (eight bytes each).
const STEPS: usize = 100;
const MOST_RUNS: usize = 8 << 20;

/// One byte a pixel, 255 = regenerate.
pub struct Paint {
    pub w: u32,
    pub h: u32,
    pub px: Vec<u8>,
    pub tex: ImageId,
    /// What it is shown in.
    pub tint: [u8; 3],
    past: Vec<Patch>,
    future: Vec<Patch>,
    stroke: Option<Stroke>,
    /// Where the last stroke ended: a click with Shift held goes on from there.
    end: Option<(f32, f32)>,
    /// Bumped on every change, so a request snapshot is taken only once per state.
    pub version: u64,
    /// The version last looked through for anything painted, and whether there was (see [`Paint::painted`]).
    looked: Cell<Option<(u64, bool)>>,
    /// The version last hashed, and its hash (see [`Paint::hash`]).
    hashed: Cell<Option<(u64, u64)>>,
}

/// The stroke under way, in pixels of the mask.
struct Stroke {
    r: f32,
    on: bool,
    /// The mask before it, and all of it touched since.
    was: Vec<u8>,
    all: Option<Dirty>,
    from: (f32, f32),
    last: (f32, f32),
    line: Option<Line>,
}

/// The straight part of a stroke, which follows the pointer: from where, the mask without it, what it covers now.
struct Line {
    from: (f32, f32),
    under: Vec<u8>,
    now: Option<Dirty>,
}

/// What a part of the mask was, in runs of one value.
struct Patch {
    at: Dirty,
    runs: Vec<(u32, u8)>,
}

impl Patch {
    fn of(px: &[u8], w: u32, at: Dirty) -> Patch {
        let mut runs: Vec<(u32, u8)> = Vec::new();
        for y in at.1..at.1 + at.3 {
            let mut row = &px[(y * w + at.0) as usize..][..at.2 as usize];
            while let Some(&v) = row.first() {
                let n = same(row, v);
                match runs.last_mut() {
                    Some((had, of)) if *of == v => *had += n as u32,
                    _ => runs.push((n as u32, v)),
                }
                row = &row[n..];
            }
        }
        Patch { at, runs }
    }

    fn put(&self, px: &mut [u8], w: u32) {
        let mut runs = self.runs.iter().copied();
        let (mut left, mut v) = (0, 0);
        for y in self.at.1..self.at.1 + self.at.3 {
            let mut row = &mut px[(y * w + self.at.0) as usize..][..self.at.2 as usize];
            while !row.is_empty() {
                if left == 0 {
                    let Some(next) = runs.next() else { return };
                    (left, v) = (next.0 as usize, next.1);
                }
                let n = left.min(row.len());
                let (now, rest) = std::mem::take(&mut row).split_at_mut(n);
                now.fill(v);
                (left, row) = (left - n, rest);
            }
        }
    }
}

/// How many of the first bytes are all `v`: eight at a time.
fn same(row: &[u8], v: u8) -> usize {
    let all = u64::from_ne_bytes([v; 8]);
    let words = row.chunks_exact(8).take_while(|c| u64::from_ne_bytes((*c).try_into().unwrap_or_default()) == all).count() * 8;
    words + row[words..].iter().take_while(|b| **b == v).count()
}

impl Paint {
    /// A mask of these pixels over `pic`.
    pub fn new(w: u32, h: u32, px: Vec<u8>, pic: Option<Pic>) -> Paint {
        let tint = pic.map_or(imgops::MASK_TINTS[0], |p| imgops::tint_over(&pics::samples(p, 48)));
        let tex = fluent::queue_live_image(w, h);
        let p = Paint { w, h, px, tex, tint, past: Vec::new(), future: Vec::new(), stroke: None, end: None, version: 0, looked: Default::default(), hashed: Default::default() };
        p.upload((0, 0, w, h));
        p
    }

    fn upload(&self, at: Dirty) {
        pics::write(self.tex, at, imgops::mask_overlay(&self.px, self.w, at, self.tint));
    }

    fn changed(&mut self, at: Option<Dirty>) {
        if let Some(at) = at {
            self.upload(at);
            self.version += 1;
            // (known without looking through all of it with every move of the pointer)
            if self.stroke.as_ref().is_some_and(|s| s.on) {
                self.looked.set(Some((self.version, true)));
            }
        }
    }

    fn whole(&self) -> Dirty {
        (0, 0, self.w, self.h)
    }

    /// Whether anything is painted on it (looked for once per state: it is drawn every frame).
    pub fn painted(&self) -> bool {
        if let Some((v, any)) = self.looked.get()
            && v == self.version
        {
            return any;
        }
        let any = self.px.iter().any(|v| *v > 0);
        self.looked.set(Some((self.version, any)));
        any
    }

    /// A hash of what is painted (worked out once per state: every run and every save asks).
    pub fn hash(&self) -> u64 {
        if let Some((v, h)) = self.hashed.get()
            && v == self.version
        {
            return h;
        }
        let h = imgops::hash64(&self.px);
        self.hashed.set(Some((self.version, h)));
        h
    }

    pub fn release(&self) {
        fluent::release_image(self.tex);
    }

    // ---------------------------------------------------------------- strokes

    /// Whether a stroke is under way.
    #[cfg(test)]
    pub fn held(&self) -> bool {
        self.stroke.is_some()
    }

    /// A brush of radius `r` comes down at `at`, to paint or to erase.
    pub fn press(&mut self, at: (f32, f32), r: f32, on: bool) {
        self.lift();
        let was = self.px.clone();
        let all = imgops::stroke_mask(&mut self.px, self.w, self.h, at, at, r, on);
        self.stroke = Some(Stroke { r, on, was, all, from: at, last: at, line: None });
        self.changed(all);
    }

    /// It is drawn on to `to`, in a straight line from where it came down (or from where it was when `straight` began).
    pub fn draw(&mut self, to: (f32, f32), straight: bool) {
        let Some(s) = &mut self.stroke else { return };
        let (w, h) = (self.w, self.h);
        if !straight {
            s.line = None;
            if (s.last.0 - to.0).hypot(s.last.1 - to.1) < 0.25 {
                return;
            }
            let at = imgops::stroke_mask(&mut self.px, w, h, s.last, to, s.r, s.on);
            s.last = to;
            s.all = imgops::union_of(s.all, at);
            return self.changed(at);
        }
        if s.last == to && s.line.is_some() {
            return;
        }
        let line = s.line.get_or_insert_with(|| Line { from: s.last, under: self.px.clone(), now: None });
        let before = line.now;
        if let Some(d) = before {
            imgops::copy_part(&line.under, &mut self.px, w, d);
        }
        line.now = imgops::stroke_mask(&mut self.px, w, h, line.from, to, s.r, s.on);
        s.last = to;
        s.all = imgops::union_of(s.all, line.now);
        let at = imgops::union_of(before, line.now);
        self.changed(at);
    }

    /// A click, not a stroke: it goes straight on from where the last stroke ended.
    pub fn join(&mut self) {
        let Some((s, end)) = self.stroke.as_mut().zip(self.end) else { return };
        let at = imgops::stroke_mask(&mut self.px, self.w, self.h, end, s.from, s.r, s.on);
        s.last = s.from;
        s.all = imgops::union_of(s.all, at);
        self.changed(at);
    }

    /// The brush is lifted: a step to go back by.
    pub fn lift(&mut self) {
        let Some(s) = self.stroke.take() else { return };
        self.end = Some(s.last);
        if let Some(at) = s.all {
            self.step(&s.was, at);
        }
    }

    /// Changes all of it at once.
    pub fn all(&mut self, f: impl FnOnce(&mut [u8])) {
        self.lift();
        let was = self.px.clone();
        f(&mut self.px);
        if self.px != was {
            let at = self.whole();
            self.step(&was, at);
            self.changed(Some(at));
        }
    }

    // ---------------------------------------------------------------- back and forward

    fn step(&mut self, was: &[u8], at: Dirty) {
        self.past.push(Patch::of(was, self.w, at));
        self.future.clear();
        // (the last one whatever it takes, those before it as far as there is room)
        let mut runs = 0;
        let kept = self.past.iter().rev().take(STEPS).take_while(|p| {
            let first = runs == 0;
            runs += p.runs.len();
            first || runs <= MOST_RUNS
        });
        let over = self.past.len() - kept.count();
        self.past.drain(..over);
    }

    pub fn can(&self, back: bool) -> bool {
        !(if back { &self.past } else { &self.future }).is_empty()
    }

    /// One step back, or forward again.
    pub fn go(&mut self, back: bool) {
        self.lift();
        let Some(p) = (if back { &mut self.past } else { &mut self.future }).pop() else { return };
        let now = Patch::of(&self.px, self.w, p.at);
        p.put(&mut self.px, self.w);
        (if back { &mut self.future } else { &mut self.past }).push(now);
        self.end = None;
        self.changed(Some(p.at));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty(w: u32, h: u32) -> Paint {
        Paint::new(w, h, vec![0; (w * h) as usize], None)
    }

    fn at(p: &Paint, x: u32, y: u32) -> u8 {
        p.px[(y * p.w + x) as usize]
    }

    #[test]
    fn strokes_go_back_and_forward() {
        let mut p = empty(200, 100);
        p.press((20.0, 50.0), 8.0, true);
        p.draw((60.0, 50.0), false);
        p.draw((100.0, 80.0), false);
        assert!(p.held());
        p.lift();
        assert!(!p.held() && at(&p, 40, 50) == 255 && at(&p, 80, 65) == 255 && at(&p, 150, 20) == 0);
        let one = p.px.clone();
        p.press((40.0, 50.0), 4.0, false);
        p.lift();
        assert_eq!(at(&p, 40, 50), 0);
        let two = p.px.clone();
        p.all(|px| px.iter_mut().for_each(|v| *v = 255 - *v));
        assert_eq!((at(&p, 40, 50), at(&p, 150, 20)), (255, 255));
        // nothing changed: no step
        p.all(|_| {});
        for was in [&two, &one] {
            p.go(true);
            assert!(p.px == *was);
        }
        p.go(true);
        assert!(!p.painted() && !p.can(true) && p.can(false));
        for now in [&one, &two] {
            p.go(false);
            assert!(p.px == *now);
        }
        // (another stroke from here: what was undone is gone)
        p.press((5.0, 5.0), 2.0, true);
        p.lift();
        assert!(!p.can(false));
    }

    #[test]
    fn a_straight_stroke_follows_the_pointer_and_leaves_nothing_behind() {
        let mut p = empty(200, 200);
        p.press((20.0, 20.0), 5.0, true);
        p.draw((180.0, 40.0), true);
        assert_eq!(at(&p, 100, 30), 255);
        p.draw((100.0, 180.0), true);
        assert_eq!((at(&p, 100, 30), at(&p, 60, 100)), (0, 255), "the line where it was a moment ago is gone");
        p.lift();
        let mut once = empty(200, 200);
        once.press((20.0, 20.0), 5.0, true);
        once.draw((100.0, 180.0), false);
        assert!(p.px == once.px, "as one drawn there at once");
        // from freehand into straight: what was drawn stays
        p.all(|px| px.fill(0));
        p.press((20.0, 20.0), 5.0, true);
        p.draw((20.0, 100.0), false);
        p.draw((100.0, 20.0), true);
        p.draw((100.0, 100.0), true);
        assert_eq!((at(&p, 20, 60), at(&p, 60, 60), at(&p, 60, 100)), (255, 0, 255));
        p.go(true);
        assert!(!p.painted(), "one step, line and all");
        // a click with Shift: straight from the end of the last stroke
        p.press((20.0, 20.0), 5.0, true);
        p.lift();
        p.press((180.0, 20.0), 5.0, true);
        p.join();
        p.lift();
        assert_eq!((at(&p, 100, 20), at(&p, 100, 40)), (255, 0));
        p.go(true);
        assert_eq!((at(&p, 20, 20), at(&p, 100, 20)), (255, 0));
    }

    #[test]
    fn what_is_kept_to_go_back_is_bounded() {
        let mut p = empty(64, 64);
        for i in 0..STEPS + 20 {
            p.all(|px| px.fill(if i % 2 == 0 { 1 } else { 255 }));
        }
        assert_eq!(p.past.len(), STEPS);
        // noise takes a run a pixel, and is put back as it was
        let noise: Vec<u8> = (0..64u32 * 64).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        p.all(|px| px.copy_from_slice(&noise));
        p.all(|px| px.fill(0));
        p.go(true);
        assert!(p.px == noise);
    }

    #[test]
    fn runs_of_one_value() {
        for n in [0usize, 1, 7, 8, 9, 23, 64] {
            let mut row = vec![5u8; n];
            row.push(6);
            assert_eq!(same(&row, 5), n);
        }
    }
}
