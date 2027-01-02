//! What meshoptimizer packs a glTF's numbers into (EXT_meshopt_compression, KHR_meshopt_compression), unpacked: vertices
//! as bytes that change little from one to the next, triangles as what they share with the ones before, and the filters
//! that turn whole numbers back into directions, turns and floats.

/// `count` items of `stride` bytes (none: it is broken).
pub fn unpack(b: &[u8], count: usize, stride: usize, mode: &str, filter: &str) -> Option<Vec<u8>> {
    // (an item takes no room at all only when it is packed: a limit of its own for what a few bytes may become)
    let size = count.checked_mul(stride).filter(|s| *s <= b.len().saturating_mul(4096).min(1 << 31))?;
    let mut out = match mode {
        "ATTRIBUTES" => vertices(b, count, stride, size)?,
        "TRIANGLES" | "INDICES" if matches!(stride, 2 | 4) => {
            let ids = if mode == "TRIANGLES" { triangles(b, count)? } else { indices(b, count)? };
            ids.into_iter().flat_map(|i| i.to_le_bytes().into_iter().take(stride)).collect()
        }
        _ => return None,
    };
    match (filter, stride) {
        ("NONE", _) => {}
        ("OCTAHEDRAL", 4) => out.chunks_exact_mut(4).for_each(|c| {
            let v = octahedral([c[0], c[1], c[2]].map(|x| f32::from(x as i8)), 127.0);
            (0..3).for_each(|i| c[i] = v[i] as i8 as u8);
        }),
        ("OCTAHEDRAL", 8) => out.chunks_exact_mut(8).for_each(|c| {
            let v = octahedral([0, 2, 4].map(|i| f32::from(i16::from_le_bytes([c[i], c[i + 1]]))), 32767.0);
            (0..3).for_each(|i| c[i * 2..i * 2 + 2].copy_from_slice(&(v[i] as i16).to_le_bytes()));
        }),
        ("QUATERNION", 8) => out.chunks_exact_mut(8).for_each(|c| {
            let v: [i16; 4] = std::array::from_fn(|i| i16::from_le_bytes([c[i * 2], c[i * 2 + 1]]));
            let s = std::f32::consts::FRAC_1_SQRT_2 / f32::from(v[3] | 3);
            let [x, y, z] = [v[0], v[1], v[2]].map(|v| f32::from(v) * s);
            let w = (1.0 - x * x - y * y - z * z).max(0.0).sqrt();
            let most = (v[3] & 3) as usize;
            for (k, n) in [x, y, z, w].into_iter().enumerate() {
                let i = (most + 1 + k) % 4;
                c[i * 2..i * 2 + 2].copy_from_slice(&((n * 32767.0).round() as i16).to_le_bytes());
            }
        }),
        ("EXPONENTIAL", s) if s % 4 == 0 => out.chunks_exact_mut(4).for_each(|c| {
            let v = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            let f = ((v << 8) >> 8) as f32 * 2f32.powi(v >> 24);
            c.copy_from_slice(&f.to_le_bytes());
        }),
        ("COLOR", 4) => out.chunks_exact_mut(4).for_each(|c| {
            let v = color([i32::from(c[0]), i32::from(c[1] as i8), i32::from(c[2] as i8), i32::from(c[3])], 255.0);
            (0..4).for_each(|i| c[i] = v[i] as u8);
        }),
        ("COLOR", 8) => out.chunks_exact_mut(8).for_each(|c| {
            let n = |i: usize| u16::from_le_bytes([c[i * 2], c[i * 2 + 1]]);
            let v = color([i32::from(n(0)), i32::from(n(1) as i16), i32::from(n(2) as i16), i32::from(n(3))], 65535.0);
            (0..4).for_each(|i| c[i * 2..i * 2 + 2].copy_from_slice(&(v[i] as u16).to_le_bytes()));
        }),
        _ => return None,
    }
    Some(out)
}

fn octahedral([mut x, mut y, one]: [f32; 3], most: f32) -> [f32; 3] {
    let z = one - x.abs() - y.abs();
    let t = z.min(0.0);
    x += if x >= 0.0 { t } else { -t };
    y += if y >= 0.0 { t } else { -t };
    let s = most / (x * x + y * y + z * z).sqrt().max(1e-12);
    [x, y, z].map(|v| (v * s).round())
}

fn color([y, co, cg, a]: [i32; 4], most: f32) -> [f32; 4] {
    // (how many bits it has: the highest of its alpha's)
    let mut all = a;
    [1, 2, 4, 8].iter().for_each(|s| all |= all >> s);
    let s = most / all.max(1) as f32;
    [y + co - cg, y + cg, y - co - cg, ((a << 1) & all) | (a & 1)].map(|v| (v as f32 * s).round().clamp(0.0, most))
}

/// The bytes of a run, sixteen at a time, each group in as few bits as its largest takes.
fn bytes(b: &[u8], at: &mut usize, count: usize, bits: [u8; 4], out: &mut Vec<u8>) -> Option<()> {
    out.clear();
    let groups = count.div_ceil(16);
    let head = b.get(*at..*at + groups.div_ceil(4))?;
    *at += head.len();
    for g in 0..groups {
        let bits = bits[(head[g / 4] >> (g % 4 * 2) & 3) as usize];
        match bits {
            0 => out.extend([0; 16]),
            8 => {
                out.extend(b.get(*at..*at + 16)?);
                *at += 16;
            }
            _ => {
                let small = b.get(*at..*at + 2 * bits as usize)?;
                *at += small.len();
                let full = (1u8 << bits) - 1;
                for i in 0..16 {
                    let from = i * bits as usize;
                    // (one bit each: the lowest is the first; more: the highest)
                    let shift = if bits == 1 { from % 8 } else { 8 - bits as usize - from % 8 };
                    let v = small[from / 8] >> shift & full;
                    out.push(if v == full {
                        *at += 1;
                        *b.get(*at - 1)?
                    } else {
                        v
                    });
                }
            }
        }
    }
    Some(())
}

fn vertices(b: &[u8], count: usize, stride: usize, size: usize) -> Option<Vec<u8>> {
    if !(4..=256).contains(&stride) || stride % 4 != 0 || b.first()? & 0xF0 != 0xA0 || b[0] & 15 > 1 {
        return None;
    }
    let newer = b[0] & 15 == 1;
    let tail = stride + if newer { stride / 4 } else { 0 };
    let pad = tail.max(if newer { 24 } else { 32 });
    let end = b.len().checked_sub(pad).filter(|e| *e >= 1)?;
    let mut last = b[b.len() - tail..][..stride].to_vec();
    let ways = &b[b.len() - tail + stride..];
    let block = (8192 / stride & !15).min(256);
    let mut out = vec![0u8; size];
    let mut at = 1;
    let mut four: [Vec<u8>; 4] = Default::default();
    for from in (0..count).step_by(block) {
        let n = block.min(count - from);
        let control = if newer { b.get(at..at + stride / 4)? } else { &[] };
        at += control.len();
        for k in (0..stride).step_by(4) {
            for (j, run) in four.iter_mut().enumerate() {
                match control.get(k / 4).map(|c| c >> (j * 2) & 3) {
                    None => bytes(b, &mut at, n, [0, 2, 4, 8], run)?,
                    Some(0) => bytes(b, &mut at, n, [0, 1, 2, 4], run)?,
                    Some(1) => bytes(b, &mut at, n, [1, 2, 4, 8], run)?,
                    Some(2) => {
                        run.clear();
                        run.resize(n, 0);
                    }
                    Some(_) => {
                        run.clear();
                        run.extend(b.get(at..at + n)?);
                        at += n;
                    }
                }
            }
            let way = if newer { ways[k / 4] } else { 0 };
            let old = &mut last[k..k + 4];
            let mut put = |i: usize, v: [u8; 4]| out[(from + i) * stride + k..][..4].copy_from_slice(&v);
            match way & 3 {
                0 => {
                    for i in 0..n {
                        (0..4).for_each(|j| old[j] = old[j].wrapping_add((four[j][i] >> 1) ^ (four[j][i] & 1).wrapping_neg()));
                        put(i, [old[0], old[1], old[2], old[3]]);
                    }
                }
                1 => {
                    let mut p = [u16::from_le_bytes([old[0], old[1]]), u16::from_le_bytes([old[2], old[3]])];
                    for i in 0..n {
                        for (h, p) in p.iter_mut().enumerate() {
                            let v = u16::from_le_bytes([four[h * 2][i], four[h * 2 + 1][i]]);
                            *p = p.wrapping_add((v >> 1) ^ (v & 1).wrapping_neg());
                        }
                        let [a, b] = p.map(u16::to_le_bytes);
                        put(i, [a[0], a[1], b[0], b[1]]);
                    }
                    let [a, b] = p.map(u16::to_le_bytes);
                    old.copy_from_slice(&[a[0], a[1], b[0], b[1]]);
                }
                2 => {
                    let mut p = u32::from_le_bytes([old[0], old[1], old[2], old[3]]);
                    for i in 0..n {
                        p ^= u32::from_le_bytes([four[0][i], four[1][i], four[2][i], four[3][i]]).rotate_right(u32::from(way >> 4));
                        put(i, p.to_le_bytes());
                    }
                    old.copy_from_slice(&p.to_le_bytes());
                }
                _ => return None,
            }
        }
        if at > end {
            return None;
        }
    }
    (at == end).then_some(out)
}

/// A whole number of as many bytes as it takes, seven bits each.
fn number(b: &[u8], at: &mut usize) -> Option<u32> {
    let mut v = 0u32;
    for k in 0..5 {
        let c = *b.get(*at)?;
        *at += 1;
        v |= u32::from(c & 127).checked_shl(k * 7).unwrap_or(0);
        if c < 128 {
            break;
        }
    }
    Some(v)
}
/// How far on, or back.
fn step(v: u32) -> u32 {
    (v >> 1) ^ (v & 1).wrapping_neg()
}

/// The last sixteen edges and vertices, which the next triangle is most likely to share.
struct Near {
    edges: [[u32; 2]; 16],
    edge: usize,
    points: [u32; 16],
    point: usize,
}

impl Near {
    fn edge(&mut self, a: u32, b: u32) {
        self.edges[self.edge] = [a, b];
        self.edge = (self.edge + 1) & 15;
    }
    fn point(&mut self, v: u32, new: bool) {
        self.points[self.point] = v;
        self.point = (self.point + usize::from(new)) & 15;
    }
    fn back(&self, k: usize) -> u32 {
        self.points[self.point.wrapping_sub(k) & 15]
    }
}

fn triangles(b: &[u8], count: usize) -> Option<Vec<u32>> {
    if count % 3 != 0 || b.len() < 1 + count / 3 + 16 || b[0] & 0xF0 != 0xE0 || b[0] & 15 > 1 {
        return None;
    }
    let most = if b[0] & 15 >= 1 { 13 } else { 15 };
    let (codes, end) = (&b[1..1 + count / 3], b.len() - 16);
    let table = &b[end..];
    let mut at = 1 + count / 3;
    let mut near = Near { edges: [[u32::MAX; 2]; 16], edge: 0, points: [u32::MAX; 16], point: 0 };
    let (mut next, mut last) = (0u32, 0u32);
    let fresh = |next: &mut u32| {
        *next = next.wrapping_add(1);
        next.wrapping_sub(1)
    };
    let mut out = Vec::with_capacity(count);
    for code in codes {
        if at > end {
            return None;
        }
        let code = *code as usize;
        if code < 0xF0 {
            let [a, b1] = near.edges[near.edge.wrapping_sub(1 + (code >> 4)) & 15];
            let third = code & 15;
            let c = if third < most {
                let c = if third == 0 { fresh(&mut next) } else { near.back(1 + third) };
                near.point(c, third == 0);
                c
            } else {
                // (13, 14: one before or after the last told; 15: as far from it as is said)
                last = last.wrapping_add(match third {
                    15 => step(number(b, &mut at)?),
                    13 => u32::MAX,
                    _ => 1,
                });
                near.point(last, true);
                last
            };
            near.edge(c, b1);
            near.edge(a, c);
            out.extend([a, b1, c]);
            continue;
        }
        let (told, aux) = if code < 0xFE {
            (true, table[code & 15])
        } else {
            at += 1;
            (false, *b.get(at - 1)?)
        };
        let (second, third) = ((aux >> 4) as usize, (aux & 15) as usize);
        if !told && aux == 0 {
            next = 0;
        }
        let mut a = if told || code == 0xFE { fresh(&mut next) } else { 0 };
        let mut v = [second, third].map(|k| if k == 0 { fresh(&mut next) } else { near.back(k) });
        if !told {
            for (free, v) in [(code == 0xFF, &mut a)].into_iter().chain([second, third].map(|k| k == 15).into_iter().zip(&mut v)) {
                if free {
                    last = last.wrapping_add(step(number(b, &mut at)?));
                    *v = last;
                }
            }
        }
        let [b1, c] = v;
        near.point(a, true);
        near.point(b1, second == 0 || (!told && second == 15));
        near.point(c, third == 0 || (!told && third == 15));
        near.edge(b1, a);
        near.edge(c, b1);
        near.edge(a, c);
        out.extend([a, b1, c]);
    }
    (at == end).then_some(out)
}

fn indices(b: &[u8], count: usize) -> Option<Vec<u32>> {
    if b.len() < 1 + count + 4 || b[0] & 0xF0 != 0xD0 || b[0] & 15 > 1 {
        return None;
    }
    let (mut at, end) = (1, b.len() - 4);
    let mut last = [0u32; 2];
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let v = number(&b[..end], &mut at)?;
        let l = &mut last[(v & 1) as usize];
        *l = l.wrapping_add(step(v >> 1));
        out.push(*l);
    }
    (at == end).then_some(out)
}
