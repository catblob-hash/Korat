//! Panoramas: all that is around one point, in a picture twice as wide as it is high (equirectangular). Its middle is the front, its left and
//! right edges meet behind, its first row is straight up. What a camera in the middle sees of one, what cameras saw put back into one, and one
//! turned about. Angles are in degrees: yaw above 0 looks to the right, pitch above 0 up, roll above 0 tips the camera to the right.

use image::{GrayImage, Rgba32FImage, RgbaImage};

use crate::light::{self, cubic};

type V3 = [f32; 3];

/// The six sides of a cube: how a camera that sees 90° stands for each. (In the order of the 3D render's six views.)
pub const SIDES: [(f32, f32); 6] = [(0.0, 0.0), (-90.0, 0.0), (180.0, 0.0), (90.0, 0.0), (0.0, 90.0), (0.0, -90.0)];

/// Whether a picture can be one: twice as wide as high, but for what rounding does.
pub fn is(w: u32, h: u32) -> bool {
    h > 0 && w.abs_diff(h.saturating_mul(2)) <= (w / 100).max(1)
}

pub fn checked((w, h): (u32, u32)) -> Result<(), String> {
    if is(w, h) { Ok(()) } else { Err(format!("全景图要是等距柱状投影的，宽是高的两倍：这张是 {w} × {h}")) }
}

/// How a camera is turned.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Turn([V3; 3]);

impl Turn {
    pub fn new(yaw: f32, pitch: f32, roll: f32) -> Turn {
        let [(sy, cy), (sp, cp), (sr, cr)] = [yaw, pitch, roll].map(|a| f64::from(a).to_radians().sin_cos());
        // (its right, its up and its front, in the world's: x right, y up, z front)
        let (right, up, front) = ([cy, 0.0, -sy], [-sy * sp, cp, -cy * sp], [sy * cp, sp, cy * cp]);
        let mix = |a: f64, b: f64| -> V3 { std::array::from_fn(|i| (right[i] * a + up[i] * b) as f32) };
        Turn([mix(cr, -sr), mix(sr, cr), front.map(|v| v as f32)])
    }

    /// A way as the camera has it, in the world.
    fn out(&self, v: V3) -> V3 {
        std::array::from_fn(|i| self.0[0][i] * v[0] + self.0[1][i] * v[1] + self.0[2][i] * v[2])
    }

    /// A way in the world, as the camera has it.
    fn back(&self, v: V3) -> V3 {
        std::array::from_fn(|k| self.0[k][0] * v[0] + self.0[k][1] * v[1] + self.0[k][2] * v[2])
    }
}

/// A camera: how it is turned, and how far to the side it sees (half its width, at a distance of 1).
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub turn: Turn,
    pub reach: f32,
}

impl Camera {
    /// `fov`: how wide it sees.
    pub fn new(turn: Turn, fov: f32) -> Camera {
        Camera { turn, reach: (fov.clamp(0.1, 179.0) / 2.0).to_radians().tan() }
    }
}

/// What a picture is made of, a point as four numbers: its colour, weighed with how much it covers, and that.
pub trait Points: Sync {
    fn size(&self) -> (u32, u32);
    fn at(&self, x: u32, y: u32) -> [f32; 4];
}

impl Points for RgbaImage {
    fn size(&self) -> (u32, u32) {
        self.dimensions()
    }
    #[inline]
    fn at(&self, x: u32, y: u32) -> [f32; 4] {
        let [r, g, b, a] = self[(x, y)].0.map(|v| f32::from(v) / 255.0);
        [r * a, g * a, b * a, a]
    }
}

impl Points for Rgba32FImage {
    fn size(&self) -> (u32, u32) {
        self.dimensions()
    }
    #[inline]
    fn at(&self, x: u32, y: u32) -> [f32; 4] {
        let [r, g, b, a] = self[(x, y)].0;
        [r * a, g * a, b * a, a]
    }
}

impl Points for GrayImage {
    fn size(&self) -> (u32, u32) {
        self.dimensions()
    }
    #[inline]
    fn at(&self, x: u32, y: u32) -> [f32; 4] {
        let v = f32::from(self[(x, y)][0]) / 255.0;
        [v, v, v, 1.0]
    }
}

/// A picture made of such points.
pub trait Made: Sized {
    fn made(w: u32, h: u32, px: Vec<f32>) -> Self;
}

/// The colour of a point that covers `p[3]`.
#[inline]
fn colour(p: &[f32]) -> [f32; 4] {
    if p[3] > 1e-5 { [p[0] / p[3], p[1] / p[3], p[2] / p[3], p[3].min(1.0)] } else { [0.0; 4] }
}

impl Made for RgbaImage {
    fn made(w: u32, h: u32, px: Vec<f32>) -> Self {
        RgbaImage::from_raw(w, h, px.chunks_exact(4).flat_map(|p| colour(p).map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)).collect()).unwrap_or_default()
    }
}

impl Made for Rgba32FImage {
    fn made(w: u32, h: u32, mut px: Vec<f32>) -> Self {
        px.chunks_exact_mut(4).for_each(|p| p.copy_from_slice(&colour(p)));
        Rgba32FImage::from_raw(w, h, px).unwrap_or_default()
    }
}

impl Made for GrayImage {
    fn made(w: u32, h: u32, px: Vec<f32>) -> Self {
        GrayImage::from_raw(w, h, px.chunks_exact(4).map(|p| (p[0].clamp(0.0, 1.0) * 255.0).round() as u8).collect()).unwrap_or_default()
    }
}

/// The point of a picture at (x, y), pixels, between those around it: 2 × 2, or (`fine`) 4 × 4. `edge`: which pixel one outside is.
#[inline]
fn between(x: f32, y: f32, fine: bool, edge: impl Fn(i64, i64) -> [f32; 4]) -> [f32; 4] {
    let (x, y) = (x - 0.5, y - 0.5);
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let (x0, y0) = (x0 as i64, y0 as i64);
    let (mut out, mut least, mut most) = ([0f32; 4], [f32::INFINITY; 4], [f32::NEG_INFINITY; 4]);
    let mut add = |dx: i64, dy: i64, w: f32| {
        let p = edge(x0 + dx, y0 + dy);
        (0..4).for_each(|c| out[c] += p[c] * w);
        if (0..2).contains(&dx) && (0..2).contains(&dy) {
            (0..4).for_each(|c| (least[c], most[c]) = (least[c].min(p[c]), most[c].max(p[c])));
        }
    };
    if !fine {
        for (dx, dy, w) in [(0, 0, (1.0 - fx) * (1.0 - fy)), (1, 0, fx * (1.0 - fy)), (0, 1, (1.0 - fx) * fy), (1, 1, fx * fy)] {
            add(dx, dy, w);
        }
        return out;
    }
    let taps = |f: f32| [cubic(1.0 + f), cubic(f), cubic(1.0 - f), cubic(2.0 - f)];
    let (tx, ty) = (taps(fx), taps(fy));
    for (dy, wy) in (-1..).zip(ty) {
        for (dx, wx) in (-1..).zip(tx) {
            add(dx, dy, wx * wy);
        }
    }
    // (never past the four around it: beside a sun, or a post, there is no ring)
    std::array::from_fn(|c| out[c].max(least[c]).min(most[c]))
}

/// What a panorama has where one looks along `v` (of any length).
#[inline]
pub fn along<P: Points + ?Sized>(pano: &P, v: V3, fine: bool) -> [f32; 4] {
    let (w, h) = pano.size();
    let (wide, high) = (i64::from(w), i64::from(h));
    let x = (v[0].atan2(v[2]) / std::f32::consts::TAU + 0.5) * w as f32;
    let y = (0.5 - v[1].atan2(v[0].hypot(v[2])) / std::f32::consts::PI) * h as f32;
    between(x, y, fine, |x, y| {
        // (over a pole: down the other side)
        let (x, y) = if y < 0 { (x + wide / 2, -1 - y) } else if y >= high { (x + wide / 2, 2 * high - 1 - y) } else { (x, y) };
        pano.at(x.rem_euclid(wide) as u32, y.clamp(0, high - 1) as u32)
    })
}

/// How many points a side a pixel is looked at with, so that nothing is passed over: `finer` pixels of what is seen lie in one of what is made.
fn steps(finer: f32) -> u32 {
    // (as fine or coarser: one, from the 4 × 4 around it)
    if finer <= 1.25 { 1 } else { (finer.ceil() as u32).min(8) }
}

/// Every pixel of a picture as the mean of `n` × `n` points in it.
fn painted<M: Made>(w: u32, h: u32, n: u32, f: impl Fn(f32, f32) -> [f32; 4] + Sync) -> M {
    let mut px = vec![0f32; w as usize * h as usize * 4];
    let share = 1.0 / (n * n) as f32;
    light::rows(&mut px, w as usize * 4, |y, row| {
        for (x, p) in row.chunks_exact_mut(4).enumerate() {
            for i in 0..n * n {
                let at = |v: usize, k: u32| v as f32 + (k as f32 + 0.5) / n as f32;
                let q = f(at(x, i % n), at(y, i / n));
                (0..4).for_each(|c| p[c] += q[c] * share);
            }
        }
    });
    M::made(w, h, px)
}

/// What a camera in the middle of a panorama sees, as a picture of w × h.
pub fn seen<P: Points + Made>(pano: &P, cam: Camera, w: u32, h: u32) -> P {
    // (in the middle of the picture, where a pixel is widest)
    let finer = pano.size().0 as f32 / std::f32::consts::TAU * (2.0 * cam.reach / w as f32);
    let n = steps(finer);
    let k = 2.0 * cam.reach / w as f32;
    painted(w, h, n, |x, y| along(pano, cam.turn.out([(x - w as f32 / 2.0) * k, (h as f32 / 2.0 - y) * k, 1.0]), n == 1))
}

/// A panorama turned as a camera is: what that looked at is its middle then. `undo`: turned back.
pub fn turned<P: Points + Made>(pano: &P, turn: Turn, undo: bool) -> P {
    let (w, h) = pano.size();
    painted(w, h, 1, |x, y| {
        let v = way(x / w as f32, y / h as f32);
        along(pano, if undo { turn.back(v) } else { turn.out(v) }, true)
    })
}

/// The same about the upright axis alone, by whole pixels: nothing is worked out anew.
pub fn shifted<P: image::Pixel + 'static>(pano: &image::ImageBuffer<P, Vec<P::Subpixel>>, by: i64) -> image::ImageBuffer<P, Vec<P::Subpixel>> {
    let w = i64::from(pano.width());
    image::ImageBuffer::from_fn(pano.width(), pano.height(), |x, y| pano[((i64::from(x) + by).rem_euclid(w) as u32, y)])
}

/// Where one looks at a place of a panorama (shares of its sides).
#[inline]
fn way(u: f32, v: f32) -> V3 {
    let ((sy, cy), (sp, cp)) = (((u - 0.5) * std::f32::consts::TAU).sin_cos(), ((0.5 - v) * std::f32::consts::PI).sin_cos());
    [sy * cp, sp, cy * cp]
}

/// A picture that a camera saw, to be put into a panorama; `mask`: only where it is white.
pub struct Sight<'a, P> {
    pub img: &'a P,
    pub mask: Option<&'a GrayImage>,
    pub cam: Camera,
}

/// Pictures put where their cameras saw them, one over the other, on a panorama (or on nothing) of w × h; and a mask that is white where none
/// of them is. `feather`: how many of its pixels a picture fades in over from its edges.
pub fn joined<P: Points + Made>(ground: Option<&P>, all: &[Sight<P>], w: u32, h: u32, feather: f32) -> (P, GrayImage) {
    let finer = all.iter().map(|s| s.img.size().0 as f32 / (2.0 * s.cam.reach) * (std::f32::consts::TAU / w as f32)).fold(0f32, f32::max);
    let n = steps(finer);
    let share = 1.0 / (n * n) as f32;
    // (a pixel: what is there, and how much of it no picture covers)
    let mut px = vec![0f32; w as usize * h as usize * 5];
    light::rows(&mut px, w as usize * 5, |y, row| {
        for (x, p) in row.chunks_exact_mut(5).enumerate() {
            let under = ground.map_or([0.0; 4], |g| g.at(x as u32, y as u32));
            for i in 0..n * n {
                let at = |v: usize, k: u32| v as f32 + (k as f32 + 0.5) / n as f32;
                let v = way(at(x, i % n) / w as f32, at(y, i / n) / h as f32);
                let (mut now, mut free) = (under, 1.0);
                for s in all {
                    let Some((q, a)) = s.at(v, feather, n == 1) else { continue };
                    // (where the ground has nothing, a picture that fades in has nothing to fade from)
                    let a = if now[3] <= 0.0 && a > 0.0 && s.mask.is_none() { 1.0 } else { a };
                    (0..4).for_each(|c| now[c] += (q[c] - now[c]) * a);
                    free *= 1.0 - a;
                }
                (0..4).for_each(|c| p[c] += now[c] * share);
                p[4] += free * share;
            }
        }
    });
    let mask = GrayImage::from_raw(w, h, px.chunks_exact(5).map(|p| (p[4].clamp(0.0, 1.0) * 255.0).round() as u8).collect()).unwrap_or_default();
    (P::made(w, h, px.chunks_exact(5).flat_map(|p| [p[0], p[1], p[2], p[3]]).collect()), mask)
}

impl<P: Points> Sight<'_, P> {
    /// What it has along a way in the world, and how much of that counts (none: it does not reach there).
    #[inline]
    fn at(&self, v: V3, feather: f32, fine: bool) -> Option<([f32; 4], f32)> {
        let [x, y, z] = self.cam.turn.back(v);
        if z <= 1e-6 {
            return None;
        }
        let (w, h) = self.img.size();
        let (wf, hf) = (w as f32, h as f32);
        let k = wf / (2.0 * self.cam.reach);
        let (px, py) = (x / z * k + wf / 2.0, hf / 2.0 - y / z * k);
        // (two sides of a cube meet at an edge: neither leaves a gap there)
        let slack = wf * 1e-5;
        if px < -slack || py < -slack || px > wf + slack || py > hf + slack {
            return None;
        }
        let clamped = |x: i64, y: i64| (x.clamp(0, i64::from(w) - 1) as u32, y.clamp(0, i64::from(h) - 1) as u32);
        let q = between(px, py, fine, |x, y| {
            let (x, y) = clamped(x, y);
            self.img.at(x, y)
        });
        let soft = if feather > 0.0 { (px.min(wf - px).min(py).min(hf - py) / feather).clamp(1e-3, 1.0) } else { 1.0 };
        let white = self.mask.map_or(1.0, |m| {
            between(px, py, false, |x, y| {
                let (x, y) = clamped(x, y);
                [f32::from(m.get_pixel(x, y)[0]) / 255.0; 4]
            })[0]
        });
        Some((q, soft * white))
    }
}

/// A panorama for the viewer: in 8 bits, or of light.
pub enum Around {
    Byte(RgbaImage),
    Light(light::Light),
}

/// How wide the viewer sees, a zoom of 1 and any other.
pub fn fov(zoom: f32) -> f32 {
    2.0 * (0.8 / zoom.max(1e-3)).atan().to_degrees()
}

impl Around {
    /// What one sees that looks about in it; `ev`: how many stops brighter (light alone).
    pub fn draw(&self, yaw: f32, pitch: f32, zoom: f32, ev: f32, w: u32, h: u32) -> RgbaImage {
        // (what is told is how far one sees along the shorter side)
        let reach = (fov(zoom) / 2.0).to_radians().tan() * w as f32 / w.min(h).max(1) as f32;
        let turn = Turn::new(yaw, pitch, 0.0);
        let k = 2.0 * reach / w as f32;
        let mut px = vec![0u8; w as usize * h as usize * 4];
        let draw = |px: &mut Vec<u8>, f: &(dyn Fn(V3) -> [u8; 4] + Sync)| {
            light::rows(px, w as usize * 4, |y, row| {
                for (x, p) in row.chunks_exact_mut(4).enumerate() {
                    p.copy_from_slice(&f(turn.out([(x as f32 + 0.5 - w as f32 / 2.0) * k, (h as f32 / 2.0 - y as f32 - 0.5) * k, 1.0])));
                }
            });
        };
        match self {
            Around::Byte(img) => draw(&mut px, &|v| colour(&along(img, v, false)).map(|c| (c * 255.0).round() as u8)),
            Around::Light(l) => {
                let shown = l.shown_as(light::Tone::Look, ev);
                draw(&mut px, &|v| shown(colour(&along(&l.img, v, false))));
            }
        }
        RgbaImage::from_raw(w, h, px).unwrap_or_default()
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use image::{Luma, Rgba};

    /// A panorama whose colour tells the way one looks: right, up and front, 0…1.
    pub fn told(w: u32) -> Rgba32FImage {
        let h = w / 2;
        Rgba32FImage::from_fn(w, h, |x, y| {
            let v = way((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32);
            Rgba([v[0] * 0.5 + 0.5, v[1] * 0.5 + 0.5, v[2] * 0.5 + 0.5, 1.0])
        })
    }

    fn way_of(p: &Rgba<f32>) -> V3 {
        [p[0] * 2.0 - 1.0, p[1] * 2.0 - 1.0, p[2] * 2.0 - 1.0]
    }

    fn same(a: V3, b: V3, off: f32) -> bool {
        a.iter().zip(b).all(|(a, b)| (a - b).abs() < off)
    }

    #[test]
    fn what_can_be_one() {
        assert!(is(4096, 2048) && is(2047, 1024) && is(8192, 4100) && is(3, 1));
        assert!(!is(1920, 1080) && !is(1024, 1024) && !is(0, 0) && !is(4096, 2100));
    }

    /// Right is right, up is up, and a roll tips the camera to the right (what stands leans to the left).
    #[test]
    fn a_camera_looks_where_it_is_turned() {
        let pano = told(1024);
        let middle = |yaw: f32, pitch: f32| way_of(&seen(&pano, Camera::new(Turn::new(yaw, pitch, 0.0), 60.0), 65, 65)[(32, 32)]);
        let r = 0.5f32.sqrt();
        for (yaw, pitch, v) in [(0.0, 0.0, [0.0, 0.0, 1.0]), (90.0, 0.0, [1.0, 0.0, 0.0]), (-90.0, 0.0, [-1.0, 0.0, 0.0]), (180.0, 0.0, [0.0, 0.0, -1.0]), (0.0, 90.0, [0.0, 1.0, 0.0]), (0.0, -90.0, [0.0, -1.0, 0.0]), (45.0, 0.0, [r, 0.0, r]), (0.0, 45.0, [0.0, r, r])] {
            assert!(same(middle(yaw, pitch), v, 0.01), "{yaw} {pitch}: {:?}", middle(yaw, pitch));
        }
        // (90° wide: its right edge is 45° to the right)
        let s = seen(&pano, Camera::new(Turn::new(0.0, 0.0, 0.0), 90.0), 201, 101);
        assert!(same(way_of(&s[(200, 50)]), [r, 0.0, r], 0.01) && way_of(&s[(100, 0)])[1] > 0.3);
        let s = seen(&pano, Camera::new(Turn::new(0.0, 0.0, 90.0), 90.0), 101, 101);
        assert!(way_of(&s[(0, 50)])[1] > 0.6, "the camera on its right side has the sky at its left");
        // (looking up, the front is at the lower edge)
        let s = seen(&pano, Camera::new(Turn::new(0.0, 90.0, 0.0), 90.0), 101, 101);
        assert!(way_of(&s[(50, 100)])[2] > 0.6 && way_of(&s[(100, 50)])[0] > 0.6);
    }

    #[test]
    fn a_cube_goes_back_into_a_panorama() {
        let pano = told(512);
        let faces: Vec<Rgba32FImage> = SIDES.iter().map(|(y, p)| seen(&pano, Camera::new(Turn::new(*y, *p, 0.0), 90.0), 256, 256)).collect();
        let all: Vec<Sight<Rgba32FImage>> = faces.iter().zip(SIDES).map(|(img, (y, p))| Sight { img, mask: None, cam: Camera::new(Turn::new(y, p, 0.0), 90.0) }).collect();
        let (back, free) = joined(None, &all, 512, 256, 0.0);
        assert!(free.pixels().all(|p| p[0] == 0), "no gap between the sides");
        let worst = back.pixels().zip(pano.pixels()).map(|(a, b)| (0..4).map(|c| (a[c] - b[c]).abs()).fold(0f32, f32::max)).fold(0f32, f32::max);
        assert!(worst < 0.01, "{worst}");
    }

    /// What a camera did not see is left as it was, or told by the mask.
    #[test]
    fn a_view_goes_back_where_it_was_seen() {
        let pano = RgbaImage::from_pixel(400, 200, Rgba([10, 20, 30, 255]));
        let cam = Camera::new(Turn::new(90.0, 0.0, 0.0), 60.0);
        let red = RgbaImage::from_pixel(100, 100, Rgba([255, 0, 0, 255]));
        let put = |ground: Option<&RgbaImage>, mask: Option<&GrayImage>, feather: f32| joined(ground, &[Sight { img: &red, mask, cam }], 400, 200, feather);
        let (o, free) = put(Some(&pano), None, 0.0);
        assert_eq!((o[(300, 100)].0, o[(100, 100)].0, free[(300, 100)][0], free[(100, 100)][0]), ([255, 0, 0, 255], [10, 20, 30, 255], 0, 255));
        // (30° to each side: 33 pixels)
        assert!(o[(300 + 32, 100)][0] == 255 && o[(300 + 35, 100)][0] == 10);
        let (o, _) = put(None, None, 0.0);
        assert_eq!((o[(300, 100)].0, o[(100, 100)].0), ([255, 0, 0, 255], [0; 4]));
        let half = GrayImage::from_fn(100, 100, |x, _| Luma([if x < 50 { 255 } else { 0 }]));
        let (o, free) = put(Some(&pano), Some(&half), 0.0);
        assert_eq!((o[(290, 100)][0], o[(310, 100)][0], free[(310, 100)][0]), (255, 10, 255));
        let (o, _) = put(Some(&pano), None, 25.0);
        assert!(o[(300, 100)][0] == 255 && (11..200).contains(&o[(300 + 30, 100)][0]));
    }

    #[test]
    fn turned_and_back() {
        let pano = told(512);
        let turn = Turn::new(30.0, 40.0, 20.0);
        let there = turned(&pano, turn, false);
        assert!(same(way_of(&there[(256, 128)]), turn.0[2], 0.02), "what it looked at is the middle");
        let back = turned(&there, turn, true);
        let worst = back.pixels().zip(pano.pixels()).map(|(a, b)| (0..3).map(|c| (a[c] - b[c]).abs()).fold(0f32, f32::max)).fold(0f32, f32::max);
        assert!(worst < 0.02, "{worst}");
        // (by whole pixels it is the same as worked out)
        let (a, b) = (shifted(&pano, 128), turned(&pano, Turn::new(90.0, 0.0, 0.0), false));
        assert!(a.iter().zip(b.iter()).all(|(a, b)| (a - b).abs() < 1e-3) && shifted(&a, -128) == pano);
    }

    /// Made large, an edge is one step from one side to the other, with nothing beside it that is in neither.
    #[test]
    fn large_ones_have_no_rings() {
        let edge = Rgba32FImage::from_fn(64, 32, |x, _| if x < 32 { Rgba([0.05, 50.0, 0.0, 1.0]) } else { Rgba([1.0, 0.0, 0.0, 1.0]) });
        let s = seen(&edge, Camera::new(Turn::new(0.0, 0.0, 0.0), 40.0), 200, 20);
        let row: Vec<[f32; 4]> = (0..200).map(|x| s[(x, 10)].0).collect();
        assert!(row.windows(2).all(|w| w[0][0] <= w[1][0] + 1e-5 && w[0][1] >= w[1][1] - 1e-4) && row[0][1] > 49.9 && row[199][0] > 0.999);
    }

    /// Made small, a fine pattern is its mean and not a few of its points; and light over 1 stays.
    #[test]
    fn small_ones_pass_nothing_over() {
        let fine = Rgba32FImage::from_fn(2048, 1024, |x, _| { let v = if x % 2 == 0 { 40.0 } else { 0.0 }; Rgba([v, v, v, 1.0]) });
        let s = seen(&fine, Camera::new(Turn::new(0.0, 0.0, 0.0), 90.0), 64, 64);
        assert!(s.pixels().all(|p| (12.0..28.0).contains(&p[0])));
    }

    #[test]
    fn the_viewer_and_the_node_see_the_same() {
        let pano = told(512);
        let l = light::Light { img: pano.clone(), gain: 1.0 };
        let a = Around::Light(l.clone()).draw(40.0, 10.0, 1.0, 0.0, 80, 80);
        let b = light::Light { img: seen(&pano, Camera::new(Turn::new(40.0, 10.0, 0.0), fov(1.0)), 80, 80), gain: 1.0 }.look(0.0);
        assert!(a.iter().zip(b.iter()).all(|(a, b)| a.abs_diff(*b) <= 2));
        assert!((fov(1.0) - 77.3).abs() < 0.1 && fov(4.0) < 25.0);
    }
}
