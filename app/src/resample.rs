//! Resampling RGBA8 pictures to the size they are shown at, so the GPU then draws them texel for pixel.
//!
//! Going down: whole boxes first while more than twice too large (cheap, and nothing a box loses there is visible after
//! the rest), then Lanczos-3. Going up: Catmull-Rom. Both are separable passes with 14-bit fixed-point weights, the sums
//! held in registers through every tap (NEON widening multiply-adds on aarch64: a pixel's four channels a lane each
//! across a row, sixteen bytes of a row at a time down a column); colour is premultiplied by alpha while filtered (the
//! caller says whether there is any alpha at all). The sums are integers, so the order they are added in changes
//! nothing.

/// The weights of a pass sum to `1 << BITS`.
const BITS: u32 = 14;
const HALF: i32 = 1 << (BITS - 1);

/// Each output index of one axis: the first input index it reads and its weights.
struct Taps {
    start: Vec<u32>,
    count: Vec<u16>,
    /// `stride` weights per output index (the unused ones zero).
    weights: Vec<i16>,
    stride: usize,
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let p = std::f64::consts::PI * x;
        p.sin() / p
    }
}

fn lanczos3(x: f64) -> f64 {
    if x.abs() < 3.0 { sinc(x) * sinc(x / 3.0) } else { 0.0 }
}

fn catmull_rom(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        1.5 * x * x * x - 2.5 * x * x + 1.0
    } else if x < 2.0 {
        -0.5 * x * x * x + 2.5 * x * x - 4.0 * x + 2.0
    } else {
        0.0
    }
}

/// The taps of an axis whose `extent` input pixels (the last one may be partly there: `n_in` is the whole ones and that
/// one) become `n_out`.
fn taps(n_in: usize, extent: f64, n_out: usize) -> Taps {
    let scale = extent / n_out as f64;
    let (filter, support): (fn(f64) -> f64, f64) = if scale > 1.0 { (lanczos3, 3.0) } else { (catmull_rom, 2.0) };
    let stretch = scale.max(1.0);
    let radius = support * stretch;
    // (a multiple of four, the rest zero: a pass may then read four taps at a time)
    let stride = ((radius.ceil() as usize) * 2 + 1).next_multiple_of(4);
    let mut t = Taps { start: Vec::with_capacity(n_out), count: Vec::with_capacity(n_out), weights: vec![0; n_out * stride], stride };
    let mut w = vec![0f64; stride];
    for i in 0..n_out {
        let center = (i as f64 + 0.5) * scale;
        let lo = ((center - radius + 0.5).floor().max(0.0) as usize).min(n_in - 1);
        let hi = ((center + radius + 0.5).floor() as usize).clamp(lo + 1, n_in).min(lo + stride);
        let mut sum = 0.0;
        for (k, j) in (lo..hi).enumerate() {
            w[k] = filter((j as f64 + 0.5 - center) / stretch);
            sum += w[k];
        }
        let n = hi - lo;
        let row = &mut t.weights[i * stride..i * stride + n];
        // (rounded each, then what rounding lost or added goes to the largest, so they sum to exactly one)
        let mut total = 0i32;
        let mut big = 0;
        for k in 0..n {
            let v = (w[k] / sum * f64::from(1 << BITS)).round() as i32;
            row[k] = v as i16;
            total += v;
            if w[k] > w[big] {
                big = k;
            }
        }
        row[big] = (i32::from(row[big]) + (1 << BITS) - total) as i16;
        t.start.push(lo as u32);
        t.count.push(n as u16);
    }
    t
}

#[inline]
fn clamp_u8(v: i32) -> u8 {
    (v >> BITS).clamp(0, 255) as u8
}

/// One output pixel of a row: the pixels' channels times their weights, as `clamp_u8` makes them. `px` holds whole
/// groups of four (the weights past the taps zero).
#[cfg(target_arch = "aarch64")]
#[inline]
fn pixel(px: &[[i16; 4]], weights: &[i16]) -> [u8; 4] {
    use std::arch::aarch64::*;
    let n = px.len().min(weights.len()) / 4 * 4;
    let (p, w) = (px.as_ptr().cast::<i16>(), weights.as_ptr());
    // SAFETY: NEON is always there on aarch64; every load reads below `n` pixels and weights.
    unsafe {
        // (the channels across the lanes, four taps a turn into four sums, so no sum waits on the one before)
        let (mut a, mut b, mut c, mut d) = (vdupq_n_s32(HALF), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0));
        let mut k = 0;
        while k < n {
            let wt = vld1_s16(w.add(k));
            let (p01, p23) = (vld1q_s16(p.add(k * 4)), vld1q_s16(p.add(k * 4 + 8)));
            a = vmlal_lane_s16::<0>(a, vget_low_s16(p01), wt);
            b = vmlal_high_lane_s16::<1>(b, p01, wt);
            c = vmlal_lane_s16::<2>(c, vget_low_s16(p23), wt);
            d = vmlal_high_lane_s16::<3>(d, p23, wt);
            k += 4;
        }
        let sum = vqshrun_n_s32::<{ BITS as i32 }>(vaddq_s32(vaddq_s32(a, b), vaddq_s32(c, d)));
        vget_lane_u32::<0>(vreinterpret_u32_u8(vqmovn_u16(vcombine_u16(sum, sum)))).to_ne_bytes()
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn pixel(px: &[[i16; 4]], weights: &[i16]) -> [u8; 4] {
    let mut acc = [HALF; 4];
    for (p, &wt) in px.iter().zip(weights) {
        for c in 0..4 {
            acc[c] += i32::from(p[c]) * i32::from(wt);
        }
    }
    acc.map(clamp_u8)
}

/// Rows of `w_in` pixels to rows of `w_out`.
fn horizontal(src: &[u8], w_in: usize, rows: usize, t: &Taps, w_out: usize) -> Vec<u8> {
    let mut out = vec![0u8; w_out * rows * 4];
    // (a row widened to i16 first: each tap is then one widening multiply-add of a pixel's four channels)
    // (and three more, zero, for a last group of four taps)
    let mut wide = vec![[0i16; 4]; w_in + 3];
    for (row_in, row_out) in src.chunks_exact(w_in * 4).take(rows).zip(out.chunks_exact_mut(w_out * 4)) {
        for (d, p) in wide.iter_mut().zip(row_in.chunks_exact(4)) {
            *d = [i16::from(p[0]), i16::from(p[1]), i16::from(p[2]), i16::from(p[3])];
        }
        for (x, px) in row_out.chunks_exact_mut(4).enumerate() {
            let (s, n) = (t.start[x] as usize, (t.count[x] as usize).next_multiple_of(4));
            let weights = &t.weights[x * t.stride..x * t.stride + n];
            px.copy_from_slice(&pixel(&wide[s..s + n], weights));
        }
    }
    out
}

/// `h_in` rows (each `row` bytes) to `h_out`.
fn vertical(src: &[u8], row: usize, t: &Taps, h_out: usize) -> Vec<u8> {
    let mut out = vec![0u8; row * h_out];
    #[cfg(not(target_arch = "aarch64"))]
    let mut acc = vec![0i32; row];
    for (y, row_out) in out.chunks_exact_mut(row).enumerate() {
        let (s, n) = (t.start[y] as usize, t.count[y] as usize);
        let weights = &t.weights[y * t.stride..y * t.stride + n];
        let rows = &src[s * row..(s + n) * row];
        #[cfg(target_arch = "aarch64")]
        column(rows, row, weights, row_out);
        #[cfg(not(target_arch = "aarch64"))]
        {
            acc.fill(HALF);
            for (k, &wt) in weights.iter().enumerate() {
                for (a, &v) in acc.iter_mut().zip(&rows[k * row..(k + 1) * row]) {
                    *a += i32::from(v) * i32::from(wt);
                }
            }
            for (o, &a) in row_out.iter_mut().zip(&acc) {
                *o = clamp_u8(a);
            }
        }
    }
    out
}

/// One output row of the vertical pass: `rows` (`weights.len()` of them, each `row` bytes) weighted.
#[cfg(target_arch = "aarch64")]
fn column(rows: &[u8], row: usize, weights: &[i16], out: &mut [u8]) {
    use std::arch::aarch64::*;
    assert!(rows.len() >= weights.len() * row && out.len() >= row);
    let (src, dst) = (rows.as_ptr(), out.as_mut_ptr());
    // SAFETY: NEON is always there on aarch64; every load is within a row below `weights.len()` and every store within
    // `row` bytes of `out` (asserted above).
    unsafe {
        // (16 bytes at a time down every tap, the sums in registers; narrowed with saturation: as `clamp_u8`)
        let mut x = 0;
        while x + 16 <= row {
            let (mut a, mut b, mut c, mut d) = (vdupq_n_s32(HALF), vdupq_n_s32(HALF), vdupq_n_s32(HALF), vdupq_n_s32(HALF));
            for (k, &wt) in weights.iter().enumerate() {
                let v = vld1q_u8(src.add(k * row + x));
                let (lo, hi) = (vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(v))), vreinterpretq_s16_u16(vmovl_high_u8(v)));
                a = vmlal_n_s16(a, vget_low_s16(lo), wt);
                b = vmlal_high_n_s16(b, lo, wt);
                c = vmlal_n_s16(c, vget_low_s16(hi), wt);
                d = vmlal_high_n_s16(d, hi, wt);
            }
            let lo = vcombine_u16(vqshrun_n_s32::<{ BITS as i32 }>(a), vqshrun_n_s32::<{ BITS as i32 }>(b));
            let hi = vcombine_u16(vqshrun_n_s32::<{ BITS as i32 }>(c), vqshrun_n_s32::<{ BITS as i32 }>(d));
            vst1q_u8(dst.add(x), vcombine_u8(vqmovn_u16(lo), vqmovn_u16(hi)));
            x += 16;
        }
        while x < row {
            let a = weights.iter().enumerate().fold(HALF, |a, (k, &wt)| a + i32::from(*src.add(k * row + x)) * i32::from(wt));
            *dst.add(x) = clamp_u8(a);
            x += 1;
        }
    }
}

/// Whole `kx` x `ky` boxes averaged (the last ones of a row or column partial). Answers the new size.
fn boxes(src: &[u8], w: usize, h: usize, kx: usize, ky: usize) -> (Vec<u8>, usize, usize) {
    let (bw, bh) = (w.div_ceil(kx), h.div_ceil(ky));
    let mut out = vec![0u8; bw * bh * 4];
    let mut sums = vec![0u32; w * 4];
    for by in 0..bh {
        let (y0, y1) = (by * ky, ((by + 1) * ky).min(h));
        sums.fill(0);
        for y in y0..y1 {
            for (s, &v) in sums.iter_mut().zip(&src[y * w * 4..(y + 1) * w * 4]) {
                *s += u32::from(v);
            }
        }
        let rows = (y1 - y0) as u32;
        let row_out = &mut out[by * bw * 4..(by + 1) * bw * 4];
        for bx in 0..bw {
            let (x0, x1) = (bx * kx, ((bx + 1) * kx).min(w));
            let count = rows * (x1 - x0) as u32;
            let mut acc = [0u32; 4];
            for x in x0..x1 {
                for c in 0..4 {
                    acc[c] += sums[x * 4 + c];
                }
            }
            for c in 0..4 {
                row_out[bx * 4 + c] = ((acc[c] + count / 2) / count) as u8;
            }
        }
    }
    (out, bw, bh)
}

/// `src` averaged over whole `k` x `k` boxes (the last ones partial), with the size that makes.
pub fn shrink(src: &[u8], w: u32, h: u32, k: u32) -> (Vec<u8>, u32, u32) {
    if k <= 1 {
        return (src.to_vec(), w, h);
    }
    let (px, bw, bh) = boxes(src, w as usize, h as usize, k as usize, k as usize);
    (px, bw as u32, bh as u32)
}

/// Straight alpha to premultiplied, in place.
pub fn premultiply(px: &mut [u8]) {
    for p in px.chunks_exact_mut(4) {
        let a = u32::from(p[3]);
        if a != 255 {
            for c in &mut p[..3] {
                *c = ((u32::from(*c) * a + 127) / 255) as u8;
            }
        }
    }
}

/// Premultiplied to straight alpha, in place.
pub fn unpremultiply(px: &mut [u8]) {
    for p in px.chunks_exact_mut(4) {
        let a = u32::from(p[3]);
        match a {
            255 => {}
            0 => p[..3].fill(0),
            _ => {
                for c in &mut p[..3] {
                    *c = ((u32::from(*c) * 255 + a / 2) / a).min(255) as u8;
                }
            }
        }
    }
}

/// Whether every pixel is solid.
pub fn opaque(px: &[u8]) -> bool {
    px.chunks_exact(4).all(|p| p[3] == 255)
}

/// `src` (`w` x `h`, RGBA, premultiplied when it has alpha) as `w_out` x `h_out`, premultiplied the same way.
pub fn resize(src: &[u8], w: u32, h: u32, w_out: u32, h_out: u32) -> Vec<u8> {
    let (w, h, w_out, h_out) = (w as usize, h as usize, w_out.max(1) as usize, h_out.max(1) as usize);
    if (w, h) == (w_out, h_out) {
        return src.to_vec();
    }
    // (boxes while more than twice too large; the filter then maps the boxes' true extent, partial last ones too)
    let (kx, ky) = ((w / w_out / 2).max(1), (h / h_out / 2).max(1));
    let reduced;
    let (src, w_in, h_in) = if kx > 1 || ky > 1 {
        let (px, bw, bh) = boxes(src, w, h, kx, ky);
        reduced = px;
        (&reduced[..], bw, bh)
    } else {
        (src, w, h)
    };
    let (ext_x, ext_y) = (w as f64 / kx as f64, h as f64 / ky as f64);
    let wide = if w_in == w_out && kx == 1 { src.to_vec() } else { horizontal(src, w_in, h_in, &taps(w_in, ext_x, w_out), w_out) };
    if h_in == h_out && ky == 1 { wide } else { vertical(&wide, w_out * 4, &taps(h_in, ext_y, h_out), h_out) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(w: u32, h: u32, px: [u8; 4]) -> Vec<u8> {
        px.repeat((w * h) as usize)
    }

    #[test]
    fn flat_stays_flat() {
        for (w, h, wo, ho) in [(1024, 1024, 300, 300), (640, 480, 1300, 975), (2048, 1152, 97, 55), (7, 5, 3, 2), (3, 2, 7, 5), (1, 1, 9, 9)] {
            let out = resize(&flat(w, h, [200, 30, 90, 255]), w, h, wo, ho);
            assert_eq!(out.len(), (wo * ho * 4) as usize);
            assert!(out.chunks_exact(4).all(|p| p == [200, 30, 90, 255]), "{w}x{h} -> {wo}x{ho}");
        }
    }

    #[test]
    fn weights_sum_to_one() {
        for (n, ext, m) in [(1024usize, 1024.0, 333usize), (100, 100.0, 1000), (5, 4.5, 2), (3, 3.0, 1)] {
            let t = taps(n, ext, m);
            for i in 0..m {
                let s: i32 = t.weights[i * t.stride..(i + 1) * t.stride].iter().map(|&v| i32::from(v)).sum();
                assert_eq!(s, 1 << BITS);
                assert!(t.start[i] as usize + t.count[i] as usize <= n);
            }
        }
    }

    #[test]
    fn same_size_is_the_same() {
        let src: Vec<u8> = (0..64 * 48 * 4).map(|i| (i * 37 % 251) as u8).collect();
        assert_eq!(resize(&src, 64, 48, 64, 48), src);
    }

    #[test]
    fn halving_averages() {
        // 1 px black / white stripes halved: grey, not the stripes' alias (away from the edges, where the window is
        // cut and lopsided)
        let src: Vec<u8> = (0..256 * 4).flat_map(|i| if i % 2 == 0 { [0, 0, 0, 255] } else { [255, 255, 255, 255] }).collect();
        let grey = |out: &[u8], w: usize| out.chunks_exact(4).enumerate().all(|(i, p)| (3..w - 3).contains(&(i % w)).then_some((120..=135).contains(&p[0])).unwrap_or(true));
        let out = resize(&src, 256, 4, 128, 2);
        assert!(grey(&out, 128), "{:?}", &out[..32]);
        // and a quarter (boxes then the filter)
        let out = resize(&src, 256, 4, 64, 1);
        assert!(grey(&out, 64), "{:?}", &out[..32]);
    }

    #[test]
    fn shrink_averages_boxes() {
        // 3 x 3 boxes of a 7 x 4 picture: 3 x 2 of them, the last column and row partial
        let src: Vec<u8> = (0..7 * 4).flat_map(|i| [(i * 9) as u8, 7, 0, 255]).collect();
        let (out, w, h) = shrink(&src, 7, 4, 3);
        assert_eq!((w, h), (3, 2));
        let mean = |xs: &[u32]| (xs.iter().sum::<u32>() + xs.len() as u32 / 2) / xs.len() as u32;
        assert_eq!(u32::from(out[0]), mean(&[0, 1, 2, 7, 8, 9, 14, 15, 16].map(|i| i * 9)));
        assert_eq!(u32::from(out[3 * 4]), mean(&[21u32, 22, 23].map(|i| i * 9)));
        assert_eq!(out[5 * 4], 27 * 9);
        assert!(out.chunks_exact(4).all(|p| p[1..] == [7, 0, 255]));
        assert_eq!(shrink(&src, 7, 4, 1), (src.clone(), 7, 4));
    }

    #[test]
    fn alpha_round_trip() {
        let mut px = vec![200, 100, 50, 128, 10, 20, 30, 0, 255, 255, 255, 255];
        premultiply(&mut px);
        assert_eq!(&px[4..8], &[0, 0, 0, 0]);
        unpremultiply(&mut px);
        assert!((i32::from(px[0]) - 200).abs() <= 2 && (i32::from(px[1]) - 100).abs() <= 2);
        assert_eq!(&px[8..], &[255, 255, 255, 255]);
        assert!(!opaque(&px));
    }
}
