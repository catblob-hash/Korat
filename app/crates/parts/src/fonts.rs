//! A font file as the previews have it: its names, unpacked, a line drawn in it.

#[derive(Clone, Debug, Default, PartialEq)]
pub struct FontNames {
    pub family: Option<String>,
    pub subfamily: Option<String>,
    pub full_name: Option<String>,
    pub version: Option<String>,
    pub designer: Option<String>,
}

fn be16(b: &[u8], at: usize) -> Option<usize> {
    Some(u16::from_be_bytes(b.get(at..at + 2)?.try_into().ok()?) as usize)
}

fn be32(b: &[u8], at: usize) -> Option<usize> {
    Some(u32::from_be_bytes(b.get(at..at + 4)?.try_into().ok()?) as usize)
}

/// The names an OpenType or TrueType font gives itself, from its `name` table. A malformed table says nothing.
pub fn read_font_names(bytes: &[u8]) -> Option<FontNames> {
    let tag = be32(bytes, 0)?;
    if tag != 0x0001_0000 && tag != 0x4f54_544f && tag != 0x7472_7565 {
        return None;
    }
    let tables = be16(bytes, 4)?;
    let mut name_offset = None;
    for i in 0..tables {
        let record = 12 + i * 16;
        if be32(bytes, record)? == 0x6e61_6d65 {
            name_offset = Some(be32(bytes, record + 8)?);
        }
    }
    let name_offset = name_offset?;
    let count = be16(bytes, name_offset + 2)?;
    let storage = name_offset + be16(bytes, name_offset + 4)?;
    let mut found: [Option<(String, u8)>; 10] = Default::default();
    for i in 0..count {
        let record = name_offset + 6 + i * 12;
        let (Some(platform), Some(encoding), Some(language), Some(name_id), Some(length), Some(offset)) = (be16(bytes, record), be16(bytes, record + 2), be16(bytes, record + 4), be16(bytes, record + 6), be16(bytes, record + 8), be16(bytes, record + 10)) else { break };
        let offset = storage + offset;
        if ![1, 2, 4, 5, 9].contains(&name_id) || offset + length > bytes.len() {
            continue;
        }
        let raw = &bytes[offset..offset + length];
        let text = if platform == 3 || platform == 0 {
            String::from_utf16_lossy(&raw.chunks_exact(2).map(|c| u16::from_be_bytes([c[0], c[1]])).collect::<Vec<_>>())
        } else if platform == 1 && encoding == 0 {
            raw.iter().map(|b| *b as char).collect()
        } else {
            continue;
        };
        // English (US) Windows names first, then any Unicode name, then whatever Mac Roman has.
        let score = if platform == 3 && language == 0x409 { 3 } else if platform == 3 || platform == 0 { 2 } else { 1 };
        if found[name_id].as_ref().is_none_or(|(_, s)| *s < score) {
            found[name_id] = Some((text.trim().to_owned(), score));
        }
    }
    let take = |i: usize| found[i].as_ref().map(|(t, _)| t.clone()).filter(|t| !t.is_empty());
    Some(FontNames { family: take(1), subfamily: take(2), full_name: take(4), version: take(5), designer: take(9) })
}

/// Bytes a rasterizer can read: an sfnt as it is, a WOFF unpacked, the first font of a collection by index.
pub fn sfnt_bytes(bytes: &[u8]) -> Option<Vec<u8>> {
    match bytes.get(..4)? {
        b"wOFF" => woff_to_sfnt(bytes),
        b"wOF2" => wuff::decompress_woff2(bytes).ok(),
        _ => Some(bytes.to_vec()),
    }
}

fn woff_to_sfnt(b: &[u8]) -> Option<Vec<u8>> {
    let flavor = b.get(4..8)?;
    let tables = be16(b, 12)?;
    let mut entries = Vec::with_capacity(tables);
    for i in 0..tables {
        let r = 44 + i * 20;
        let tag = b.get(r..r + 4)?.to_vec();
        let (offset, comp, orig, sum) = (be32(b, r + 4)?, be32(b, r + 8)?, be32(b, r + 12)?, b.get(r + 16..r + 20)?.to_vec());
        let raw = b.get(offset..offset + comp)?;
        let data = if comp == orig { raw.to_vec() } else { miniz_oxide::inflate::decompress_to_vec_zlib(raw).ok()? };
        entries.push((tag, sum, data));
    }
    let mut out = Vec::new();
    out.extend_from_slice(flavor);
    out.extend_from_slice(&(tables as u16).to_be_bytes());
    let log = (tables.max(1) as f32).log2().floor() as u32;
    let range = (1u16 << log) * 16;
    out.extend_from_slice(&range.to_be_bytes());
    out.extend_from_slice(&(log as u16).to_be_bytes());
    out.extend_from_slice(&((tables as u16 * 16).saturating_sub(range)).to_be_bytes());
    let mut at = 12 + tables * 16;
    let mut body = Vec::new();
    for (tag, sum, data) in &entries {
        out.extend_from_slice(tag);
        out.extend_from_slice(sum);
        out.extend_from_slice(&(at as u32).to_be_bytes());
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        body.extend_from_slice(data);
        let pad = (4 - data.len() % 4) % 4;
        body.extend(std::iter::repeat_n(0u8, pad));
        at += data.len() + pad;
    }
    out.extend_from_slice(&body);
    Some(out)
}

/// One line of text in a font of the file's own, as an alpha mask. Glyphs are placed by their advances: enough to judge a
/// typeface by, without shaping the sample like a document.
pub fn rasterize_sample(font: &[u8], sample: &str, px: f32) -> Option<(Vec<u8>, u32, u32)> {
    use swash::scale::{image::Content, Render, ScaleContext, Source};
    use swash::zeno::Format;
    use swash::FontRef;
    let face = FontRef::from_index(font, 0)?;
    let charmap = face.charmap();
    let metrics = face.metrics(&[]).scale(px);
    let glyph_metrics = face.glyph_metrics(&[]).scale(px);
    let (ascent, descent) = (metrics.ascent.ceil(), metrics.descent.ceil());
    let height = (ascent + descent).max(1.0) as u32;
    let width = sample.chars().map(|c| glyph_metrics.advance_width(charmap.map(c))).sum::<f32>().ceil().clamp(1.0, 8192.0) as u32;
    let mut mask = vec![0u8; (width * height) as usize];
    let mut context = ScaleContext::new();
    let mut scaler = context.builder(face).size(px).build();
    let mut pen = 0.0f32;
    for c in sample.chars() {
        let glyph = charmap.map(c);
        if glyph != 0 && let Some(image) = Render::new(&[Source::Outline]).format(Format::Alpha).render(&mut scaler, glyph)
            && image.content == Content::Mask
        {
            let (gx, gy) = (pen.round() as i32 + image.placement.left, ascent as i32 - image.placement.top);
            for y in 0..image.placement.height as i32 {
                for x in 0..image.placement.width as i32 {
                    let (tx, ty) = (gx + x, gy + y);
                    if tx >= 0 && ty >= 0 && (tx as u32) < width && (ty as u32) < height {
                        let v = image.data[(y as u32 * image.placement.width + x as u32) as usize];
                        let slot = &mut mask[(ty as u32 * width + tx as u32) as usize];
                        *slot = (*slot).max(v);
                    }
                }
            }
        }
        pen += glyph_metrics.advance_width(glyph);
    }
    Some((mask, width, height))
}

/// Pieces of a sample by whether the font has them. Spaces go with what surrounds them, so a word gap is never a piece of its
/// own in the system's face.
pub fn font_runs(font: &[u8], sample: &str) -> Vec<(bool, String)> {
    let Some(face) = swash::FontRef::from_index(font, 0) else { return vec![(false, sample.to_owned())] };
    let charmap = face.charmap();
    let mut runs: Vec<(bool, String)> = Vec::new();
    for c in sample.chars() {
        let has = charmap.map(c) != 0;
        match runs.last_mut() {
            Some((own, run)) if *own == has || c.is_whitespace() => run.push(c),
            _ => runs.push((has, c.to_string())),
        }
    }
    runs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpacks_a_woff_into_an_sfnt() {
        // Two tables, one deflated: what a WOFF is, built by hand.
        let plain = b"hello table data".to_vec();
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&plain, 6);
        let stored = b"stored";
        let mut woff = Vec::new();
        woff.extend_from_slice(b"wOFF");
        woff.extend_from_slice(&0x00010000u32.to_be_bytes());
        woff.extend_from_slice(&[0, 0, 0, 0]);
        woff.extend_from_slice(&2u16.to_be_bytes());
        woff.resize(44, 0);
        let first = 44 + 2 * 20;
        for (tag, offset, comp, orig) in [(b"aaaa", first, packed.len(), plain.len()), (b"bbbb", first + packed.len(), stored.len(), stored.len())] {
            woff.extend_from_slice(tag);
            for v in [offset as u32, comp as u32, orig as u32, 7u32] {
                woff.extend_from_slice(&v.to_be_bytes());
            }
        }
        woff.extend_from_slice(&packed);
        woff.extend_from_slice(stored);
        let sfnt = sfnt_bytes(&woff).unwrap();
        assert_eq!(&sfnt[..4], &[0, 1, 0, 0]);
        assert_eq!(be16(&sfnt, 4), Some(2));
        assert_eq!(&sfnt[12..16], b"aaaa");
        let offset = be32(&sfnt, 12 + 8).unwrap();
        assert_eq!(&sfnt[offset..offset + plain.len()], &plain[..]);
    }
}
