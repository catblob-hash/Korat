//! A square that wanders through a film: cut out of every frame at a size of its own, and laid back once something else was made of it. (What goes where is said by whoever asks for it: the
//! picture models' second pass over faces, plugins/official/picture-and-video scail_face.rs.) And what a picture's part looks like at another size.

use crate::raw::Reader;
use crate::vision::segment::Runs;
use anyhow::Result;
use image::{Rgba, RgbaImage};
use serde::Deserialize;
use serde_json::Value;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;

/// A box in pixels: from, to.
#[derive(Debug, Clone, Copy, PartialEq, Default, Deserialize)]
pub struct Box2 {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

impl Box2 {
    fn side(&self) -> f64 {
        (self.x1 - self.x0).max(self.y1 - self.y0)
    }
    fn mid(&self) -> (f64, f64) {
        ((self.x0 + self.x1) / 2.0, (self.y0 + self.y1) / 2.0)
    }
}

/// The square of a frame, and the head in it: how much of it counts there (0: no head is to be seen).
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub struct Place {
    pub x: f64,
    pub y: f64,
    pub side: f64,
    pub head: Box2,
    pub there: f64,
}

/// How much of what was made anew counts at a pixel of the video: all of it on the head, less and less around it, nothing at the square's edge.
pub fn counts(p: &Place, x: f64, y: f64) -> f64 {
    if p.there <= 0.0 {
        return 0.0;
    }
    let step = |v: f64| { let v = v.clamp(0.0, 1.0); v * v * (3.0 - 2.0 * v) };
    let (mx, my) = p.head.mid();
    let (rx, ry) = (((p.head.x1 - p.head.x0) / 2.0).max(1.0), ((p.head.y1 - p.head.y0) / 2.0).max(1.0));
    // (1: the ellipse through the middles of the head's sides; the corners of a head lie at 1.1)
    let d = (((x - mx) / rx).powi(2) + ((y - my) / ry).powi(2)).sqrt();
    let edge = (x - p.x).min(p.x + p.side - x).min(y - p.y).min(p.y + p.side - y);
    p.there * step((1.45 - d) / 0.35) * step(edge / (0.06 * p.side))
}

/// Which source pixels an output's n places take, and how much of each: cubic (a = -1/2), over more of them where it gets smaller. Place i lies at from + (i + 1/2) step.
fn taps(from: f64, step: f64, n: usize, all: usize) -> Vec<(usize, Vec<f32>)> {
    let wide = step.max(1.0);
    let cubic = |v: f64| {
        let v = v.abs();
        if v < 1.0 { (1.5 * v - 2.5) * v * v + 1.0 } else if v < 2.0 { ((-0.5 * v + 2.5) * v - 4.0) * v + 2.0 } else { 0.0 }
    };
    (0..n)
        .map(|i| {
            let m = from + (i as f64 + 0.5) * step - 0.5;
            let (a, b) = ((m - 2.0 * wide).ceil() as i64, (m + 2.0 * wide).floor() as i64);
            let first = a.clamp(0, all as i64 - 1);
            let last = b.clamp(0, all as i64 - 1);
            let mut w = vec![0f64; (last - first + 1) as usize];
            for k in a..=b {
                w[(k.clamp(first, last) - first) as usize] += cubic((k as f64 - m) / wide);
            }
            let sum: f64 = w.iter().sum();
            (first as usize, w.into_iter().map(|v| (v / sum) as f32).collect())
        })
        .collect()
}

/// A part of a picture (C bytes a pixel, sw x sh) at n x m pixels: columns lie at x + (i + 1/2) dx, rows at y + (i + 1/2) dy. Beyond its edge: the edge.
pub fn part<const C: usize>(src: &[u8], (sw, sh): (usize, usize), (x, dx, n): (f64, f64, usize), (y, dy, m): (f64, f64, usize)) -> Vec<f32> {
    let (tx, ty) = (taps(x, dx, n, sw), taps(y, dy, m, sh));
    let (top, end) = (ty.iter().map(|t| t.0).min().unwrap_or(0), ty.iter().map(|t| t.0 + t.1.len()).max().unwrap_or(0));
    let mut rows = vec![0f32; (end - top) * n * C];
    for (r, o) in (top..end).zip(rows.chunks_exact_mut((n * C).max(1))) {
        let line = &src[r * sw * C..(r + 1) * sw * C];
        for ((first, w), o) in tx.iter().zip(o.chunks_exact_mut(C)) {
            for (p, w) in line[first * C..].chunks_exact(C).zip(w) {
                for c in 0..C {
                    o[c] += w * f32::from(p[c]);
                }
            }
        }
    }
    let mut out = vec![0f32; n * m * C];
    for ((first, w), o) in ty.iter().zip(out.chunks_exact_mut((n * C).max(1))) {
        for (r, w) in w.iter().enumerate() {
            for (o, v) in o.iter_mut().zip(&rows[(first + r - top) * n * C..]) {
                *o += w * v;
            }
        }
    }
    out
}

fn byte(v: f32) -> u8 {
    v.round().clamp(0.0, 255.0) as u8
}

/// The bounds of the pixels of a w-wide frame that lie in `runs`, and how many there are.
fn bounds(runs: impl Iterator<Item = (usize, usize)>, w: usize) -> (Option<Box2>, usize) {
    let (mut b, mut n) = (Box2 { x0: f64::MAX, y0: f64::MAX, x1: 0.0, y1: 0.0 }, 0);
    for (mut a, e) in runs {
        while a < e {
            let to = e.min((a / w + 1) * w);
            let y = (a / w) as f64;
            b = Box2 { x0: b.x0.min((a % w) as f64), y0: b.y0.min(y), x1: b.x1.max((a % w + to - a) as f64), y1: b.y1.max(y + 1.0) };
            n += to - a;
            a = to;
        }
    }
    ((n > 0).then_some(b), n)
}

/// What a frame's file has at frame t.
fn frame(f: &mut std::fs::File, t: usize, px: &mut [u8]) -> Result<()> {
    f.seek(SeekFrom::Start((t * px.len()) as u64))?;
    Ok(f.read_exact(px)?)
}

/// Of every frame the box of the largest of its marks that lies for the greater part in one colour of a film of flat ones and whose longer side is more than `least`.
#[derive(Deserialize)]
pub struct Inside {
    marks: Vec<Vec<Value>>,
    film: PathBuf,
    lead: usize,
    w: usize,
    h: usize,
    colour: [u8; 3],
    least: f64,
}

pub fn inside(runs: &Runs, w: Inside) -> Result<Vec<Option<[f64; 4]>>> {
    let mut masks = std::fs::File::open(&w.film)?;
    let mut px = vec![0u8; w.w * w.h * 3];
    let mut out = Vec::with_capacity(w.marks.len());
    for (i, here) in w.marks.iter().enumerate() {
        if here.is_empty() {
            out.push(None);
            continue;
        }
        frame(&mut masks, i + w.lead, &mut px)?;
        let mut best: Option<(usize, Box2)> = None;
        for m in here {
            let own: usize = runs.set(m)?.map(|(a, b)| px[a * 3..b * 3].chunks_exact(3).filter(|p| **p == w.colour).count()).sum();
            let (Some(b), n) = bounds(runs.set(m)?, w.w) else { continue };
            if own * 2 > n && b.side() > w.least && best.is_none_or(|x| n > x.0) {
                best = Some((n, b));
            }
        }
        out.push(best.map(|(_, b)| [b.x0, b.y0, b.x1, b.y1]));
    }
    Ok(out)
}

/// A square of a picture at n x n pixels, `d` of the picture's each, from (x, y) on: see-through where the mask is not white, and beyond the picture's edge.
pub fn cut_out(im: &RgbaImage, mask: &RgbaImage, (x, y): (f64, f64), d: f64, n: u32) -> RgbaImage {
    let (w, h, k) = (im.width() as usize, im.height() as usize, n as usize);
    let flat = crate::images::opaque(im);
    let mask = if mask.dimensions() == im.dimensions() { mask.clone() } else { crate::images::resize_nearest(mask, im.width(), im.height()) };
    let white = |p: &Rgba<u8>| p[3] > 127 && (u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2])) > 3 * 127;
    let own: Vec<u8> = mask.pixels().map(|p| if white(p) { 255 } else { 0 }).collect();
    let (p, m) = (part::<4>(flat.as_raw(), (w, h), (x, d, k), (y, d, k)), part::<1>(&own, (w, h), (x, d, k), (y, d, k)));
    let mut out = RgbaImage::new(n, n);
    for i in 0..k * k {
        let (cx, cy) = ((i % k) as u32, (i / k) as u32);
        let (fx, fy) = (x + (f64::from(cx) + 0.5) * d, y + (f64::from(cy) + 0.5) * d);
        if m[i] > 127.0 && fx >= 0.0 && fy >= 0.0 && fx < w as f64 && fy < h as f64 {
            out.put_pixel(cx, cy, Rgba([byte(p[i * 4]), byte(p[i * 4 + 1]), byte(p[i * 4 + 2]), 255]));
        }
    }
    out
}

/// The squares of a film that was made out of another one, `side` pixels wide each, into three raw films (`to`): what was made; the same with the figure in it (`colour` in the film of its masks)
/// out of the source's own pixels, which are more; its mask, in the first of two colours, on the second.
#[derive(Deserialize)]
pub struct Squares {
    places: Vec<Place>,
    side: usize,
    /// the film's size
    w: usize,
    h: usize,
    made: PathBuf,
    masks: PathBuf,
    lead: usize,
    colour: [u8; 3],
    r#as: [[u8; 3]; 2],
    /// the source, its frames for these, its size, and the size at which it covers the film
    film: PathBuf,
    picks: Vec<u64>,
    fw: usize,
    fh: usize,
    cover: (u32, u32),
    to: [PathBuf; 3],
}

pub async fn squares(w: Squares) -> Result<()> {
    let mut out: Vec<std::io::BufWriter<std::fs::File>> = w.to.iter().map(|p| Ok(std::io::BufWriter::new(std::fs::File::create(p)?))).collect::<Result<_>>()?;
    let (mut made, mut masks) = (std::fs::File::open(&w.made)?, std::fs::File::open(&w.masks)?);
    let mut source = Reader::new(&w.film, "format=gbrp", "rgb24", w.fw * w.fh * 3)?;
    let (mut a, mut c) = (vec![0u8; w.w * w.h * 3], vec![0u8; w.w * w.h * 3]);
    for (t, (p, pick)) in w.places.iter().zip(&w.picks).enumerate() {
        let s = source.at(*pick).await?;
        tokio::task::block_in_place(|| -> Result<()> {
            frame(&mut made, t, &mut a)?;
            frame(&mut masks, t + w.lead, &mut c)?;
            for (f, px) in out.iter_mut().zip(inputs(&w, p, &a, s, &c)) {
                f.write_all(&px)?;
            }
            Ok(())
        })?;
    }
    for f in &mut out {
        f.flush()?;
    }
    Ok(())
}

/// One frame of each.
fn inputs(w: &Squares, p: &Place, made: &[u8], source: &[u8], colours: &[u8]) -> [Vec<u8>; 3] {
    let (fw, fh, n) = (w.w, w.h, w.side);
    let d = p.side / n as f64;
    let there = part::<3>(made, (fw, fh), (p.x, d, n), (p.y, d, n));
    // (the source's pixels under the video's: it was made to cover it, its middle)
    let (cw, ch) = (w.fw, w.fh);
    let (kx, ky) = (cw as f64 / f64::from(w.cover.0), ch as f64 / f64::from(w.cover.1));
    let (ox, oy) = (f64::from((w.cover.0 - w.w as u32) / 2), f64::from((w.cover.1 - w.h as u32) / 2));
    let sharp = part::<3>(source, (cw, ch), ((p.x + ox) * kx, d * kx, n), ((p.y + oy) * ky, d * ky, n));
    let own: Vec<u8> = colours.chunks_exact(3).map(|c| if *c == w.colour { 255 } else { 0 }).collect();
    let own = part::<1>(&own, (fw, fh), (p.x, d, n), (p.y, d, n));
    let from = there.iter().map(|v| byte(*v)).collect();
    let mut drive = Vec::with_capacity(n * n * 3);
    let mut mask = Vec::with_capacity(n * n * 3);
    for (i, m) in own.iter().enumerate() {
        let f = (m / 255.0).clamp(0.0, 1.0);
        drive.extend((0..3).map(|c| byte(there[i * 3 + c] + (sharp[i * 3 + c] - there[i * 3 + c]) * f)));
        mask.extend(if *m > 127.0 { w.r#as[0] } else { w.r#as[1] });
    }
    [from, drive, mask]
}

/// Lays a square (side x side) back into the video's frame; `off`: what its colours are brought back by.
fn lay_back(made: &mut [u8], (fw, fh): (usize, usize), p: &Place, new: &[u8], side: usize, off: [f32; 3]) {
    let (x0, y0) = (p.x.floor() as usize, p.y.floor() as usize);
    let (x1, y1) = (((p.x + p.side).ceil() as usize).min(fw), ((p.y + p.side).ceil() as usize).min(fh));
    let d = side as f64 / p.side;
    let (n, m) = (x1 - x0, y1 - y0);
    let v = part::<3>(new, (side, side), ((x0 as f64 - p.x) * d, d, n), ((y0 as f64 - p.y) * d, d, m));
    for j in 0..m {
        for i in 0..n {
            let g = counts(p, (x0 + i) as f64 + 0.5, (y0 + j) as f64 + 0.5) as f32;
            if g <= 0.0 {
                continue;
            }
            let o = &mut made[((y0 + j) * fw + x0 + i) * 3..][..3];
            for c in 0..3 {
                let old = f32::from(o[c]);
                o[c] = byte(old + g * (v[(j * n + i) * 3 + c] + off[c] - old));
            }
        }
    }
}

/// How much the new squares' colours are off, by the ground around the heads, which both have: what is to be added to it. One number a channel for the whole video, so nothing flickers.
fn drift(places: &[Place], from: &mut std::fs::File, new: &mut std::fs::File, side: usize) -> Result<[f32; 3]> {
    let (mut a, mut b) = (vec![0u8; side * side * 3], vec![0u8; side * side * 3]);
    let (mut sum, mut n) = ([0f64; 3], 0f64);
    for t in (0..places.len()).step_by((places.len() / 32).max(1)) {
        let p = &places[t];
        frame(from, t, &mut a)?;
        frame(new, t, &mut b)?;
        let d = p.side / side as f64;
        for (i, (u, v)) in a.chunks_exact(3).zip(b.chunks_exact(3)).enumerate() {
            let (x, y) = (p.x + ((i % side) as f64 + 0.5) * d, p.y + ((i / side) as f64 + 0.5) * d);
            if p.there > 0.0 && counts(p, x, y) <= 0.0 {
                n += 1.0;
                (0..3).for_each(|c| sum[c] += f64::from(u[c]) - f64::from(v[c]));
            }
        }
    }
    Ok(sum.map(|s| if n < 1.0 { 0.0 } else { (s / n).clamp(-8.0, 8.0) as f32 }))
}

/// Squares laid back into the film they came from, in its file.
#[derive(Deserialize)]
pub struct Back {
    places: Vec<Place>,
    side: usize,
    w: usize,
    h: usize,
    made: PathBuf,
    /// the squares as they were, and what became of them
    from: PathBuf,
    new: PathBuf,
}

/// -> what the new ones' colours were brought back by.
pub fn back(w: &Back) -> Result<[f32; 3]> {
    let (mut from, mut news) = (std::fs::File::open(&w.from)?, std::fs::File::open(&w.new)?);
    let off = drift(&w.places, &mut from, &mut news, w.side)?;
    let mut film = std::fs::OpenOptions::new().read(true).write(true).open(&w.made)?;
    let (mut px, mut a) = (vec![0u8; w.side * w.side * 3], vec![0u8; w.w * w.h * 3]);
    for (t, p) in w.places.iter().enumerate().filter(|p| p.1.there > 0.0) {
        frame(&mut film, t, &mut a)?;
        frame(&mut news, t, &mut px)?;
        lay_back(&mut a, (w.w, w.h), p, &px, w.side, off);
        film.seek(SeekFrom::Start((t * a.len()) as u64))?;
        film.write_all(&a)?;
    }
    Ok(off)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The square around a head of `s` pixels in the middle of (x, y), as the picture models' code has it.
    fn place(x: f64, y: f64, s: f64) -> Place {
        let side = s * 1.7;
        Place { x: x - side / 2.0, y: y - side / 2.0, side, head: Box2 { x0: x - s / 2.0, y0: y - s / 2.0, x1: x + s / 2.0, y1: y + s / 2.0 }, there: 1.0 }
    }

    #[test]
    fn what_counts_is_the_head() {
        let p = place(128.0, 128.0, 60.0);
        assert_eq!((p.side.round(), counts(&p, 128.0, 128.0), counts(&p, 157.0, 128.0)), (102.0, 1.0, 1.0));
        assert_eq!((counts(&p, p.x, 128.0), counts(&p, p.x + p.side, p.y + p.side), counts(&p, 128.0, p.y + p.side)), (0.0, 0.0, 0.0));
        let line: Vec<f64> = (0..52).map(|i| counts(&p, 128.0 + i as f64, 128.0)).collect();
        assert!(line.windows(2).all(|w| w[1] <= w[0] && w[0] - w[1] < 0.16));
        assert_eq!(counts(&Place { there: 0.0, ..p }, 128.0, 128.0), 0.0);
    }

    #[test]
    fn parts_of_pictures_lie_where_they_should() {
        // as it is; every second pixel's place; a slope stays a slope at any scale
        let px: Vec<u8> = (0..16 * 9).map(|i| (i * 7 % 251) as u8).collect();
        assert!(part::<1>(&px, (16, 9), (0.0, 1.0, 16), (0.0, 1.0, 9)).iter().zip(&px).all(|(a, b)| *a == f32::from(*b)));
        assert!(part::<1>(&px, (16, 9), (3.0, 1.0, 5), (2.0, 1.0, 4)).iter().enumerate().all(|(i, a)| *a == f32::from(px[(2 + i / 5) * 16 + 3 + i % 5])));
        let slope: Vec<u8> = (0..100 * 100).flat_map(|i| [(i % 100) as u8 * 2, (i / 100) as u8 * 2, 77]).collect();
        for (x, d, n) in [(20.0, 0.25, 160), (13.3, 1.7, 40), (30.5, 0.9, 33)] {
            let v = part::<3>(&slope, (100, 100), (x, d, n), (x, d, n));
            for i in 0..n * n {
                let (wx, wy) = ((x + ((i % n) as f64 + 0.5) * d - 0.5) * 2.0, (x + ((i / n) as f64 + 0.5) * d - 0.5) * 2.0);
                let most = if d > 1.0 { 0.1 } else { 0.02 };
                assert!((f64::from(v[i * 3]) - wx).abs() < most && (f64::from(v[i * 3 + 1]) - wy).abs() < most && (v[i * 3 + 2] - 77.0).abs() < 0.001, "{x} {d} {i}: {} {wx}", v[i * 3]);
            }
        }
    }

    /// Cut out and laid back unchanged, the video is what it was; another picture stands where the head is and nowhere else.
    #[test]
    fn laid_back_where_it_was_cut_out() {
        let (fw, fh, side) = (160usize, 96usize, 128usize);
        let film: Vec<u8> = (0..fw * fh).flat_map(|i| { let (x, y) = ((i % fw) as f64, (i / fw) as f64); [128.0 + 60.0 * (x / 17.0).sin(), 128.0 + 60.0 * (y / 13.0).cos(), 40.0 + x].map(|v| v as u8) }).collect();
        let p = place(90.0, 50.0, 30.0);
        let d = p.side / side as f64;
        let cut: Vec<u8> = part::<3>(&film, (fw, fh), (p.x, d, side), (p.y, d, side)).into_iter().map(byte).collect();
        let mut same = film.clone();
        lay_back(&mut same, (fw, fh), &p, &cut, side, [0.0; 3]);
        let worst = same.iter().zip(&film).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
        assert!(worst <= 2, "off by {worst}");
        let mut new = film.clone();
        lay_back(&mut new, (fw, fh), &p, &vec![250u8; side * side * 3], side, [-10.0, 0.0, 0.0]);
        for i in 0..fw * fh {
            let (x, y) = ((i % fw) as f64 + 0.5, (i / fw) as f64 + 0.5);
            let far = ((x - 90.0).powi(2) + (y - 50.0).powi(2)).sqrt();
            if far > 15.0 * 1.45 + 1.0 {
                assert_eq!(new[i * 3..i * 3 + 3], film[i * 3..i * 3 + 3], "{x} {y}");
            } else if far < 15.0 {
                assert_eq!(new[i * 3..i * 3 + 3], [240, 250, 250], "{x} {y}");
            }
        }
    }

    #[test]
    fn the_picture_is_cut_like_the_video() {
        // a head of 40 pixels in the middle of the figure's upper part; the figure is the left half
        let im = RgbaImage::from_fn(200, 300, |x, y| Rgba([x as u8, (y / 2) as u8, 9, 255]));
        let mask = RgbaImage::from_fn(200, 300, |x, _| if x < 100 { Rgba([255; 4]) } else { Rgba([0, 0, 0, 255]) });
        let a = cut_out(&im, &mask, (90.0 - 34.0, 30.0 - 34.0), 0.5, 136);
        // the square is 68 wide, from (56, -4): two pixels of it a pixel of the picture
        assert_eq!([(60, 60), (100, 60), (60, 3)].map(|(x, y)| a.get_pixel(x, y).0[3]), [255, 0, 0]);
        let p = a.get_pixel(60, 60).0;
        assert!((i32::from(p[0]) - (56 + 30)).abs() <= 1 && (i32::from(p[1]) - (60 / 2 - 4) / 2).abs() <= 1, "{p:?}");
    }
}
