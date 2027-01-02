//! Vectors, quaternions and matrices as 3D files have them: metres, right-handed, Y up; a matrix is its columns.

pub type V3 = [f32; 3];
/// A quaternion: x, y, z, w.
pub type Quat = [f32; 4];
pub type M4 = [[f32; 4]; 4];

pub const ONE: M4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

#[inline]
pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
pub fn mul(a: V3, s: f32) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
pub fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
pub fn len(a: V3) -> f32 {
    dot(a, a).sqrt()
}
/// Its direction (nothing's: up).
#[inline]
pub fn unit(a: V3) -> V3 {
    let l = len(a);
    if l > 1e-20 { mul(a, 1.0 / l) } else { [0.0, 1.0, 0.0] }
}
#[inline]
pub fn mix(a: V3, b: V3, t: f32) -> V3 {
    add(a, mul(sub(b, a), t))
}

pub fn times(a: &M4, b: &M4) -> M4 {
    std::array::from_fn(|c| std::array::from_fn(|r| (0..4).map(|k| a[k][r] * b[c][k]).sum()))
}
#[inline]
pub fn point(m: &M4, p: V3) -> V3 {
    std::array::from_fn(|r| m[0][r] * p[0] + m[1][r] * p[1] + m[2][r] * p[2] + m[3][r])
}
#[inline]
pub fn way(m: &M4, p: V3) -> V3 {
    std::array::from_fn(|r| m[0][r] * p[0] + m[1][r] * p[1] + m[2][r] * p[2])
}

/// The volume a matrix makes of 1 (below 0: it mirrors).
pub fn det(m: &M4) -> f32 {
    let c = |i: usize| [m[i][0], m[i][1], m[i][2]];
    dot(c(0), cross(c(1), c(2)))
}

/// What takes normals along with a matrix (its cofactors; not to length 1).
pub fn for_normals(m: &M4) -> M4 {
    let c = |i: usize| [m[i][0], m[i][1], m[i][2]];
    let s = if det(m) < 0.0 { -1.0 } else { 1.0 };
    let col = |v: V3| [v[0] * s, v[1] * s, v[2] * s, 0.0];
    [col(cross(c(1), c(2))), col(cross(c(2), c(0))), col(cross(c(0), c(1))), [0.0, 0.0, 0.0, 1.0]]
}

pub fn moved(t: V3) -> M4 {
    let mut m = ONE;
    m[3] = [t[0], t[1], t[2], 1.0];
    m
}
pub fn scaled(s: V3) -> M4 {
    let mut m = ONE;
    (m[0][0], m[1][1], m[2][2]) = (s[0], s[1], s[2]);
    m
}
pub fn turned(q: Quat) -> M4 {
    let l = q.iter().map(|x| x * x).sum::<f32>().sqrt();
    let [x, y, z, w] = if l > 1e-12 { q.map(|v| v / l) } else { [0.0, 0.0, 0.0, 1.0] };
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w), 0.0],
        [2.0 * (x * y - z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + x * w), 0.0],
        [2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y), 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}
/// A turn about an axis (0: X, 1: Y, 2: Z), in degrees.
pub fn about(axis: usize, degrees: f32) -> M4 {
    let (s, c) = degrees.to_radians().sin_cos();
    // (whole quarter turns stay whole)
    let clean = |v: f32| if v.abs() < 1e-7 { 0.0 } else { v };
    let (s, c) = (clean(s), clean(c));
    let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
    let mut m = ONE;
    (m[a][a], m[a][b], m[b][a], m[b][b]) = (c, s, -s, c);
    m
}

/// The corners of a box round points (none: a box of nothing at 0).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    pub lo: V3,
    pub hi: V3,
}

impl Bounds {
    pub fn of<'a>(points: impl IntoIterator<Item = &'a V3>) -> Bounds {
        let mut b = Bounds { lo: [f32::INFINITY; 3], hi: [f32::NEG_INFINITY; 3] };
        for p in points {
            for i in 0..3 {
                b.lo[i] = b.lo[i].min(p[i]);
                b.hi[i] = b.hi[i].max(p[i]);
            }
        }
        if b.lo[0] > b.hi[0] { Bounds { lo: [0.0; 3], hi: [0.0; 3] } } else { b }
    }
    pub fn size(&self) -> V3 {
        sub(self.hi, self.lo)
    }
    pub fn middle(&self) -> V3 {
        mul(add(self.lo, self.hi), 0.5)
    }
}
