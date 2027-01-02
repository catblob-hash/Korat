//! A video some of which was painted anew, laid into the one it came from without a seam: Laplacian pyramids, as the makers of LTX do it (ComfyUI-LTXVideo
//! pyramid_blending.py, whose pyramids are kornia's: blurred 5 x 5, halved; doubled, blurred).

use anyhow::{Context, Result};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

/// A plane of fp32.
#[derive(Clone)]
struct Plane {
    w: usize,
    h: usize,
    v: Vec<f32>,
}

const LEVELS: u32 = 7;
/// The mask is grown by this many places of its picture at 64 on the long side.
const GROWN: usize = 5;

fn mirror(i: isize, n: usize) -> usize {
    let n = n as isize;
    if n == 1 {
        return 0;
    }
    let p = 2 * (n - 1);
    let k = i.rem_euclid(p);
    (if k < n { k } else { p - k }) as usize
}

fn blur(p: &Plane) -> Plane {
    const K: [f32; 5] = [0.0625, 0.25, 0.375, 0.25, 0.0625];
    let (w, h) = (p.w, p.h);
    let mut t = vec![0f32; w * h];
    for y in 0..h {
        let (r, o) = (&p.v[y * w..(y + 1) * w], &mut t[y * w..(y + 1) * w]);
        for x in 0..w {
            o[x] = if x >= 2 && x + 2 < w { K[0] * (r[x - 2] + r[x + 2]) + K[1] * (r[x - 1] + r[x + 1]) + K[2] * r[x] } else { (0..5).map(|k| K[k] * r[mirror(x as isize + k as isize - 2, w)]).sum() };
        }
    }
    let mut v = vec![0f32; w * h];
    for y in 0..h {
        let at: [usize; 5] = std::array::from_fn(|k| mirror(y as isize + k as isize - 2, h) * w);
        for x in 0..w {
            v[y * w + x] = (0..5).map(|k| K[k] * t[at[k] + x]).sum();
        }
    }
    Plane { w, h, v }
}

fn down(p: &Plane) -> Plane {
    let b = blur(p);
    let (w, h) = (p.w / 2, p.h / 2);
    let mut v = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let i = 2 * y * p.w + 2 * x;
            v.push(0.25 * (b.v[i] + b.v[i + 1] + b.v[i + p.w] + b.v[i + p.w + 1]));
        }
    }
    Plane { w, h, v }
}

/// Bilinear, samples in the middles of their places.
fn resized(p: &Plane, w: usize, h: usize) -> Plane {
    let at = |n: usize, to: usize| -> Vec<(usize, usize, f32)> {
        (0..to)
            .map(|i| {
                let s = ((i as f32 + 0.5) * n as f32 / to as f32 - 0.5).clamp(0.0, (n - 1) as f32);
                (s as usize, (s as usize + 1).min(n - 1), s.fract())
            })
            .collect()
    };
    let (xs, ys) = (at(p.w, w), at(p.h, h));
    let mut v = Vec::with_capacity(w * h);
    for &(ya, yb, fy) in &ys {
        for &(xa, xb, fx) in &xs {
            let row = |y: usize| p.v[y * p.w + xa] * (1.0 - fx) + p.v[y * p.w + xb] * fx;
            v.push(row(ya) * (1.0 - fy) + row(yb) * fy);
        }
    }
    Plane { w, h, v }
}

fn up(p: &Plane) -> Plane {
    blur(&resized(p, 2 * p.w, 2 * p.h))
}

/// Mirrored to the right and below until its sides are multiples of `m`.
fn padded(p: &Plane, m: usize) -> Plane {
    let (w, h) = (p.w.div_ceil(m) * m, p.h.div_ceil(m) * m);
    let mut v = Vec::with_capacity(w * h);
    for y in 0..h {
        let r = mirror(y as isize, p.h) * p.w;
        v.extend((0..w).map(|x| p.v[r + mirror(x as isize, p.w)]));
    }
    Plane { w, h, v }
}

/// a where the mask is 1, b where it is 0.
fn blended(a: &Plane, b: &Plane, masks: &[Plane], levels: usize) -> Plane {
    let (w, h) = (a.w, a.h);
    let pyramid = |p: &Plane| -> Vec<Plane> {
        let mut g = vec![padded(p, 1 << levels)];
        for _ in 0..levels {
            g.push(down(g.last().unwrap()));
        }
        for l in 0..levels {
            let u = up(&g[l + 1]);
            g[l].v.iter_mut().zip(&u.v).for_each(|(x, y)| *x -= y);
        }
        g
    };
    let (a, b) = (pyramid(a), pyramid(b));
    let mix = |l: usize| Plane { w: a[l].w, h: a[l].h, v: a[l].v.iter().zip(&b[l].v).zip(&masks[l].v).map(|((x, y), m)| x * m + y * (1.0 - m)).collect() };
    let mut o = mix(levels);
    for l in (0..levels).rev() {
        o = up(&o);
        o.v.iter_mut().zip(mix(l).v).for_each(|(x, y)| *x += y);
    }
    let big = o.w;
    Plane { w, h, v: (0..h).flat_map(|y| o.v[y * big..y * big + w].to_vec()).collect() }
}

/// The mask grown (small, its largest value around, large again) and its own pyramid.
fn masks(m: Plane, levels: usize) -> Vec<Plane> {
    let k = 64.0 / m.w.max(m.h) as f32;
    let s = resized(&m, ((m.w as f32 * k).round() as usize).max(1), ((m.h as f32 * k).round() as usize).max(1));
    let mut g = s.clone();
    for y in 0..s.h {
        for x in 0..s.w {
            let mut t = 0f32;
            for v in y.saturating_sub(GROWN)..(y + GROWN + 1).min(s.h) {
                t = s.v[v * s.w + x.saturating_sub(GROWN)..v * s.w + (x + GROWN + 1).min(s.w)].iter().fold(t, |a, b| a.max(*b));
            }
            g.v[y * s.w + x] = t;
        }
    }
    let mut l = vec![padded(&resized(&g, m.w, m.h), 1 << levels)];
    for _ in 0..levels {
        l.push(down(l.last().unwrap()));
    }
    l
}

/// `made` (raw RGB8 frames of w x h) laid into `source` (the same) where `mask` (raw u8, a frame's or every frame's) is white: `made` rewritten.
pub fn into(made: &Path, source: &Path, mask: &Path, (w, h): (usize, usize), frames: usize) -> Result<()> {
    let levels = LEVELS.min((w.min(h) as f32).log2() as u32) as usize;
    let mut f = std::fs::OpenOptions::new().read(true).write(true).open(made)?;
    let (mut s, mut m) = (std::fs::File::open(source)?, std::fs::File::open(mask)?);
    let still = m.metadata()?.len() < (w * h * frames) as u64;
    let one = w * h * 3;
    let mut read_mask = |k: usize| -> Result<Vec<Plane>> {
        let mut b = vec![0u8; w * h];
        m.seek(SeekFrom::Start((k * w * h) as u64))?;
        m.read_exact(&mut b).context("the mask")?;
        Ok(masks(Plane { w, h, v: b.iter().map(|v| f32::from(*v) / 255.0).collect() }, levels))
    };
    let first = if still { Some(read_mask(0)?) } else { None };
    let (mut a, mut b) = (vec![0u8; one], vec![0u8; one]);
    for k in 0..frames {
        f.seek(SeekFrom::Start((k * one) as u64))?;
        f.read_exact(&mut a).context("the frames made")?;
        s.read_exact(&mut b).context("the video's frames")?;
        let own = if still { None } else { Some(read_mask(k)?) };
        let ms = own.as_ref().or(first.as_ref()).unwrap();
        let plane = |x: &[u8], c: usize| Plane { w, h, v: x.iter().skip(c).step_by(3).map(|v| f32::from(*v) / 255.0).collect() };
        let out: Vec<Plane> = std::thread::scope(|t| (0..3).map(|c| (plane(&a, c), plane(&b, c))).map(|(x, y)| t.spawn(move || blended(&x, &y, ms, levels))).collect::<Vec<_>>().into_iter().map(|j| j.join().unwrap()).collect());
        for (i, p) in a.chunks_exact_mut(3).enumerate() {
            for c in 0..3 {
                p[c] = (out[c].v[i].clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
        f.seek(SeekFrom::Start((k * one) as u64))?;
        f.write_all(&a)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_seam_is_blended() {
        let d = std::env::temp_dir().join(format!("korat-blend-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let (w, h) = (96usize, 64usize);
        let (made, source, mask) = (d.join("a"), d.join("b"), d.join("m"));
        // what was made is brighter by 40 and has a pattern of its own; the right half is masked
        let px = |k: usize, base: i32| (0..w * h * 3).map(|i| (base + ((i / 3 % w) as i32 % 7) + k as i32) as u8).collect::<Vec<u8>>();
        std::fs::write(&made, [px(0, 140), px(1, 140)].concat()).unwrap();
        std::fs::write(&source, [px(0, 100), px(1, 100)].concat()).unwrap();
        std::fs::write(&mask, (0..w * h).map(|i| if i % w >= 64 { 255 } else { 0 }).collect::<Vec<u8>>()).unwrap();
        into(&made, &source, &mask, (w, h), 2).unwrap();
        let o = std::fs::read(&made).unwrap();
        let at = |k: usize, x: usize| i32::from(o[(k * w * h + 32 * w + x) * 3]) - (x as i32 % 7) - k as i32;
        // far from the seam each side is its own, and it rises over it without a step
        // (the pyramid's last levels are as wide as this small picture: its ends are between the two)
        assert!(at(0, 2) < 122 && at(1, 93) > 122 && at(0, 93) - at(0, 2) > 5, "{} {}", at(0, 2), at(1, 93));
        assert!((20..90).all(|x| (at(0, x + 1) - at(0, x)).abs() < 6), "{:?}", (20..90).map(|x| at(0, x)).collect::<Vec<_>>());
        // the same picture on both sides comes back as it was
        std::fs::write(&made, [px(0, 100), px(1, 100)].concat()).unwrap();
        into(&made, &source, &mask, (w, h), 2).unwrap();
        let o = std::fs::read(&made).unwrap();
        assert!(o.iter().zip(std::fs::read(&source).unwrap()).all(|(a, b)| a.abs_diff(b) <= 1));
        let _ = std::fs::remove_dir_all(&d);
    }
}
