//! An example of a plugin that has the network: it finds pictures of The Metropolitan Museum of Art. Its function sees what is typed on its node, and
//! nothing else of its user's: that is what lets it ask the network at all.

use korat_plugin::{Call, Image, Json, Result, bail, encoded, plugin};

const API: &str = "https://collectionapi.metmuseum.org/public/collection";

plugin!("../plugin.json", { "met" => met });

fn met(call: &mut Call) -> Result {
    let query = call.text("query")?;
    if query.trim().is_empty() {
        bail!("the search is empty");
    }
    let (from, count) = (call.number("from")? as usize, call.number("count")? as usize);
    let found = call.get(&format!("{API}/v1.1/search?hasImages=true&isPublicDomain=true&offset={}&limit={}&q={}", from.max(1) - 1, count * 2, encoded(query.trim())))?.ok()?.json()?;
    let mut left = count;
    for id in found["objectIDs"].as_array().into_iter().flatten().filter_map(Json::as_u64) {
        if left == 0 {
            break;
        }
        // (a work without a picture, or one the museum has taken back since: the next one)
        let Ok(work) = call.get(&format!("{API}/v1/objects/{id}"))?.ok().and_then(|a| a.json()) else { continue };
        let Some(url) = work["primaryImageSmall"].as_str().filter(|u| !u.is_empty() && work["isPublicDomain"] == true) else { continue };
        let image = jpeg(&call.get(url)?.ok()?.body)?;
        call.give("image", image);
        call.give("title", work["title"].as_str().unwrap_or("").to_owned());
        left -= 1;
    }
    if left == count {
        bail!("nothing in the public domain found for {query:?}");
    }
    Ok(())
}

fn jpeg(bytes: &[u8]) -> Result<Image> {
    use zune_jpeg::zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions};
    let mut d = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(bytes), DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGBA));
    let pixels = d.decode()?;
    let (width, height) = d.dimensions().unwrap_or_default();
    Ok(Image { width, height, pixels })
}

#[cfg(test)]
mod tests {
    use super::*;
    use korat_plugin::{Value, json};

    #[test]
    fn a_work_without_a_picture_is_passed_over() {
        let options = json!({"query": " cats & dogs ", "from": 3, "count": 1});
        let search = format!("{API}/v1.1/search?hasImages=true&isPublicDomain=true&offset=2&limit=2&q=cats%20%26%20dogs");
        let mut call = Call::with(options.clone())
            .answering(&search, r#"{"objectIDs": [1, 2, 3]}"#)
            .answering(&format!("{API}/v1/objects/1"), r#"{"title": "a", "primaryImageSmall": "", "isPublicDomain": true}"#)
            .answering(&format!("{API}/v1/objects/2"), r#"{"title": "b", "primaryImageSmall": "https://images.metmuseum.org/CRDImages/b.jpg", "isPublicDomain": true}"#)
            .answering("https://images.metmuseum.org/CRDImages/b.jpg", include_bytes!("small.jpg").to_vec());
        met(&mut call).unwrap();
        assert!(matches!(call.given("title"), [Value::Text(t)] if t == "b"));
        assert!(matches!(call.given("image"), [Value::Image(i)] if (i.width, i.height, i.pixels.len()) == (16, 8, 512)));
        let mut none = Call::with(options).answering(&search, r#"{"objectIDs": []}"#);
        assert!(met(&mut none).unwrap_err().words().contains("nothing"));
    }
}
