//! An example of a plugin: film grain, worked on in bands over all cores; halation, on the graphics card; a look read from a file, one its user
//! picks or, on the backend, one of the model folders, as a model's weights are; the newest picture among the assets; a node that does three of these
//! one after the other, two in the app and one on the backend; and a text split into sentences.

use korat_plugin::{Call, Image, Result, bail, plugin};

plugin!("../plugin.json", { "grain" => grain, "halation" => halation, "look" => look, "newest" => newest, "sentences" => sentences });

/// Noise from -1 to 1 that goes by a place alone: the same picture and seed give the same grain, in however many bands it is made.
fn noise(x: u32, y: u32, channel: u32, seed: u32) -> f32 {
    let mut h = x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA77) ^ channel.wrapping_mul(0xC2B2_AE3D) ^ seed;
    h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
    h = (h ^ (h >> 12)).wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    // (two numbers added: more small ones than large ones, as grain has them)
    ((h & 0xFFFF) as f32 + (h >> 16) as f32) / 65535.0 - 1.0
}

fn grain(call: &mut Call) -> Result {
    let (strength, size) = (call.number("strength")? as f32 * 96.0, call.number("size")?.max(1.0) as u32);
    let (grey, seed) = (call.on("grey"), call.number("seed")? as u64);
    let seed = (seed ^ (seed >> 32)) as u32;
    let top = call.first_row();
    let mut image = call.image("image")?;
    for (y, row) in image.rows_mut().enumerate() {
        let y = (top + y) as u32 / size;
        for (x, p) in row.chunks_exact_mut(4).enumerate() {
            let x = x as u32 / size;
            let light = (p[0] as f32 * 0.299 + p[1] as f32 * 0.587 + p[2] as f32 * 0.114) / 255.0;
            let much = strength * (1.0 - light * 0.75);
            let one = noise(x, y, 0, seed);
            for (c, v) in p[..3].iter_mut().enumerate() {
                let n = if grey { one } else { noise(x, y, c as u32 + 1, seed) };
                *v = (*v as f32 + n * much + 0.5) as u8;
            }
        }
    }
    call.give("image", image);
    Ok(())
}

/// The red glow around what is bright. Its blur is hundreds of pixels wide, which is work for the graphics card.
fn halation(call: &mut Call) -> Result {
    let image = call.image("image")?;
    let (w, h) = (image.width as u32, image.height as u32);
    let radius = (call.number("radius")? as f32).clamp(1.0, 512.0);
    let how = [w as f32, h as f32, radius.round(), call.number("threshold")? as f32, call.number("strength")? as f32];
    let gpu = call.gpu()?;
    let shader = gpu.shader(include_str!("halation.wgsl"))?;
    let (picture, how) = (gpu.holding(&image.pixels)?, gpu.holding(&how)?);
    let (glow, into, made) = (gpu.buffer(image.pixels.len())?, gpu.buffer(image.pixels.len())?, gpu.buffer(image.pixels.len())?);
    let groups = [w.div_ceil(8), h.div_ceil(8), 1];
    // (each function binds what it uses: the numbers are those in the shader)
    gpu.run_at(shader, "rows", &[(0, &picture), (1, &glow), (3, &how)], groups)?;
    gpu.run_at(shader, "columns", &[(1, &glow), (2, &into), (3, &how)], groups)?;
    gpu.run_at(shader, "lay", &[(0, &picture), (2, &into), (3, &how), (4, &made)], groups)?;
    let mut out = image;
    gpu.read(&made, 0, &mut out.pixels)?;
    call.give("image", out);
    Ok(())
}

/// What a look is: for red, green and blue each what it takes of all three, and what is added (twelve numbers of 32 bits).
fn look(call: &mut Call) -> Result {
    // (from the model folders, by the name picked in the list; else the file picked in the system's dialog)
    let weights = match call.text("weights") {
        Ok(name) => call.open(&format!("models/plugin_models/{name}"))?,
        Err(_) => call.open("picked/file")?,
    };
    if weights.size() != 48 {
        bail!("no look file: it has {} bytes, not 48", weights.size());
    }
    let mut raw = [0; 48];
    weights.read_at(&mut raw, 0)?;
    let m: [f32; 12] = std::array::from_fn(|i| f32::from_le_bytes([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]]));
    let mix = call.number("mix")? as f32;
    let mut image = call.image("image")?;
    for p in image.pixels.chunks_exact_mut(4) {
        let [r, g, b] = [p[0] as f32, p[1] as f32, p[2] as f32];
        for (v, m) in p[..3].iter_mut().zip(m.chunks_exact(4)) {
            let to = r * m[0] + g * m[1] + b * m[2] + m[3] * 255.0;
            *v = (*v as f32 + (to - *v as f32) * mix + 0.5) as u8;
        }
    }
    call.give("image", image);
    Ok(())
}

fn sentences(call: &mut Call) -> Result {
    let text = call.text("text")?;
    let mut count = 0;
    let mut rest = text.trim();
    while !rest.is_empty() {
        // (a mark and what closes after it; a point only where a space or the end follows)
        let end = rest.char_indices().find_map(|(i, c)| {
            let next = i + c.len_utf8();
            let ends = matches!(c, '。' | '！' | '？' | '!' | '?' | '\n') || c == '.' && rest[next..].chars().next().is_none_or(char::is_whitespace);
            ends.then(|| next + rest[next..].chars().take_while(|c| "”’」』）)\"'！？!?。".contains(*c)).map(char::len_utf8).sum::<usize>())
        });
        let (one, after) = rest.split_at(end.unwrap_or(rest.len()));
        if !one.trim().is_empty() {
            call.give("sentences", one.trim());
            count += 1;
        }
        rest = after.trim_start();
    }
    call.give("count", count as f64);
    Ok(())
}

/// The newest picture among the outputs. (The node says that its function reads them, so it runs again when there is a newer one.)
fn newest(call: &mut Call) -> Result {
    let back = call.number("back")? as usize;
    let Some(file) = call.list("outputs")?.into_iter().filter(|f| f.name.to_ascii_lowercase().ends_with(".png")).nth(back) else { bail!("there is no such picture among the outputs") };
    let mut png = png::Decoder::new(std::io::BufReader::new(call.open(&format!("outputs/{}", file.name))?));
    png.set_transformations(png::Transformations::normalize_to_color8() | png::Transformations::ALPHA);
    let mut png = png.read_info()?;
    let mut px = vec![0; png.output_buffer_size().unwrap_or(0)];
    let (width, height) = (png.info().width as usize, png.info().height as usize);
    let i = png.next_frame(&mut px)?;
    if i.color_type == png::ColorType::GrayscaleAlpha {
        px = px[..width * height * 2].chunks_exact(2).flat_map(|p| [p[0], p[0], p[0], p[1]]).collect();
    }
    px.truncate(width * height * 4);
    call.give("image", Image { width, height, pixels: px });
    call.give("name", file.name);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use korat_plugin::{Value, json};

    #[test]
    fn bands_make_the_picture_the_whole_makes() {
        let mut image = Image::new(40, 30);
        image.pixels.iter_mut().enumerate().for_each(|(i, p)| *p = (i * 7) as u8);
        let made = |image: Image, first: usize| {
            let mut c = Call::with(json!({"strength": 0.5, "size": 3, "grey": false, "seed": 9})).and("image", image).band(first, 30);
            grain(&mut c).unwrap();
            let Value::Image(i) = c.given("image")[0].clone() else { panic!() };
            i.pixels
        };
        let part = |a: usize, b: usize| Image { width: 40, height: b - a, pixels: image.pixels[a * 160..b * 160].to_vec() };
        assert_eq!(made(image.clone(), 0), [made(part(0, 11), 0), made(part(11, 30), 11)].concat());
    }

    #[test]
    fn the_newest_picture_is_read_from_the_assets() {
        let png = |color: png::ColorType, px: &[u8]| {
            let mut out = Vec::new();
            let mut e = png::Encoder::new(&mut out, 2, 1);
            e.set_color(color);
            e.write_header().unwrap().write_image_data(px).unwrap();
            out
        };
        for (color, px, is) in [(png::ColorType::Rgb, &[1, 2, 3, 4, 5, 6][..], [1, 2, 3, 255, 4, 5, 6, 255]), (png::ColorType::Grayscale, &[7, 8][..], [7, 7, 7, 255, 8, 8, 8, 255]), (png::ColorType::Rgba, &[1, 2, 3, 4, 5, 6, 7, 8][..], [1, 2, 3, 4, 5, 6, 7, 8])] {
            let mut c = Call::with(json!({"back": 0})).holding("outputs/mcp/2.png", png(color, px)).holding("outputs/a.txt", vec![1]);
            newest(&mut c).unwrap();
            assert!(matches!(c.given("image"), [Value::Image(i)] if (i.width, i.height) == (2, 1) && i.pixels == is), "{color:?}");
            assert!(matches!(c.given("name"), [Value::Text(t)] if t == "mcp/2.png"));
        }
        assert!(newest(&mut Call::with(json!({"back": 1})).holding("outputs/a.png", vec![1])).is_err());
    }

    #[test]
    fn a_look_is_read_from_its_file() {
        let swap: Vec<u8> = [0.0f32, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0].iter().flat_map(|x| x.to_le_bytes()).collect();
        let made = |file: Vec<u8>| {
            let mut c = Call::with(json!({"mix": 1.0})).and("image", Image { width: 1, height: 1, pixels: vec![10, 20, 30, 40] }).holding("picked/file", file);
            look(&mut c).map(|()| c.given("image")[0].clone())
        };
        assert_eq!(made(swap).unwrap(), Value::Image(Image { width: 1, height: 1, pixels: vec![30, 20, 10, 40] }));
        assert!(made(vec![0; 5]).unwrap_err().words().contains("5 bytes"));
    }

    #[test]
    fn a_text_is_split_where_its_sentences_end() {
        let said = |t: &str| {
            let mut c = Call::with(json!({})).and("text", t);
            sentences(&mut c).unwrap();
            c.given("sentences").iter().map(|v| if let Value::Text(t) = v { t.clone() } else { panic!() }).collect::<Vec<_>>()
        };
        assert_eq!(said("你好！“真的吗？”是的。"), ["你好！", "“真的吗？”", "是的。"]);
        assert_eq!(said("It costs 3.50 now. Really?\nYes"), ["It costs 3.50 now.", "Really?", "Yes"]);
        assert!(said("  ").is_empty());
    }
}
