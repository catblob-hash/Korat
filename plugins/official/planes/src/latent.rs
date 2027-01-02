//! Latents as a text, the one kind of data that goes from node to node and holds any numbers: a line of JSON, `{"shape": [frames, values], "f32": base64}`.

use korat_plugin::{Error, Json, Result, bail, json};

const LETTERS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
fn base64(b: &[u8]) -> String {
    let mut s = Vec::with_capacity(b.len().div_ceil(3) * 4);
    for c in b.chunks(3) {
        let v = c.iter().chain([&0, &0]).take(3).fold(0u32, |v, b| v << 8 | u32::from(*b));
        for k in 0..4 { s.push(if k <= c.len() { LETTERS[(v >> (18 - 6 * k) & 63) as usize] } else { b'=' }); }
    }
    String::from_utf8(s).expect("letters")
}
fn bytes(s: &str) -> Option<Vec<u8>> {
    let mut of = [255u8; 256];
    for (i, l) in LETTERS.iter().enumerate() { of[*l as usize] = i as u8; }
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    let (mut v, mut n) = (0u32, 0);
    for c in s.bytes().filter(|c| *c != b'=') {
        let l = of[c as usize];
        if l > 63 { return None; }
        v = v << 6 | u32::from(l);
        n += 6;
        if n >= 8 { n -= 8; out.push((v >> n) as u8); }
    }
    Some(out)
}

/// z `[frames][dim]`.
pub fn written(z: &[f32], dim: usize) -> String {
    json!({"shape": [z.len() / dim, dim], "f32": base64(&z.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())}).to_string()
}
/// ... back; whose: the model it has to be of.
pub fn read(text: &str, dim: usize, whose: &str) -> Result<Vec<f32>> {
    let j: Json = text.trim().parse().map_err(|_| Error::new(format!("no latent of {whose}'s")))?;
    let n = |k: usize| j["shape"][k].as_u64().unwrap_or(0) as usize;
    if n(1) != dim { bail!("a latent of {} values a frame, {whose} has {dim}", n(1)); }
    let z: Vec<f32> = j["f32"].as_str().and_then(bytes).unwrap_or_default().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    if n(0) == 0 || z.len() != n(0) * dim || z.iter().any(|v| !v.is_finite()) { bail!("a latent that is not whole"); }
    Ok(z)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_latent_comes_back_as_it_was() {
        for (b, s) in [(&b"M"[..], "TQ=="), (b"Ma", "TWE="), (b"Man", "TWFu")] { assert_eq!((base64(b).as_str(), bytes(s).unwrap()), (s, b.to_vec())); }
        let z: Vec<f32> = (0..6 * 64).map(|i| (i as f32 * 0.7).sin() * 3.0).collect();
        assert_eq!(read(&written(&z, 64), 64, "a model").unwrap(), z);
        for bad in ["", "{}", "words", &written(&z, 32), &written(&z, 64).replace("[6,", "[7,")] { assert!(read(bad, 64, "a model").is_err(), "{bad}"); }
    }
}
