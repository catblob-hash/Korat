//! What a file that is no picture for the nodes looks like: a mesh, Gaussian splats and a motion from where one stands,
//! MIDI as a piano roll, a sound as its wave, a drawing (SVG), a document's first page and other kinds of pictures as they
//! are, a text and a table as they are written. Drawn here from the file, off the interface's thread: a small one for a
//! node, a tile or a loader (`ui::assets`), and what the viewer turns about, plays or reads (`ui::look3d`).

use std::path::Path;
use std::sync::Arc;

use korat_parts::fonts;
use image::RgbaImage;

use crate::graph::Ty;
use crate::mesh::{self, Scene, Shade, View, midi, motion, rig::Rig, splat};
use crate::page::{self, Page};
use crate::pano::Around;
use crate::{decode, light, sound};

/// A file read, ready to be drawn.
pub enum Thing {
    Mesh(Scene),
    /// A mesh that moves, and what there is of it.
    Moving(Rig, Vec<String>),
    Splat(splat::Splats),
    Motion(motion::Motion),
    Midi(midi::Midi),
    Sound(sound::Sound),
    Drawing(String),
    /// A picture of it, and what there is of it.
    Picture(RgbaImage, Vec<String>),
    Page(Arc<Page>),
    /// A panorama, looked at from within.
    Around(Around),
}

const FONTS: &[&str] = &["ttf", "otf", "woff", "woff2", "ttc"];
/// What the system draws the first page of, where it does.
const DRAWN: &[&str] = &["pdf", "docx", "pptx", "xlsx", "pages", "key", "numbers", "rtf", "ps", "eps", "ai"];

fn ext(path: &Path) -> String {
    path.extension().and_then(|e| e.to_str()).unwrap_or_default().to_ascii_lowercase()
}

/// Whether a file of this kind is one that is looked at here (the others open in their program).
pub fn seen(ty: Ty, path: &Path) -> bool {
    let e = ext(path);
    let e = e.as_str();
    match ty {
        Ty::Mesh | Ty::Rig | Ty::Splat | Ty::Motion | Ty::Midi | Ty::Audio => true,
        Ty::File => e == "svg" || page::has(e) || FONTS.contains(&e) || crate::outputs::is_picture(e) || ((cfg!(target_os = "macos") && !cfg!(feature = "phone") || cfg!(feature = "phone") && e == "pdf") && DRAWN.contains(&e)),
        _ => false,
    }
}

/// Whether it has another side: turned about in the viewer.
pub fn turns(ty: Ty) -> bool {
    matches!(ty, Ty::Mesh | Ty::Rig | Ty::Splat | Ty::Motion | Ty::Image)
}

/// How one first looks at a thing of this kind. (A picture is one that is all around: from its front.)
pub fn first(ty: Ty) -> View {
    if ty == Ty::Image { View { yaw: 0.0, pitch: 0.0, ..View::default() } } else { View::default() }
}

/// `1234567` as `1,234,567`.
pub fn grouped(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

pub fn clock(seconds: f32) -> String {
    if seconds < 60.0 { format!("{seconds:.1} 秒") } else { format!("{}:{:02}", seconds as u32 / 60, seconds as u32 % 60) }
}

impl Thing {
    /// What it is read as is what it is taken for, and where it is not that after all, what its name says.
    pub fn load(ty: Ty, path: &Path) -> Result<Thing, String> {
        let first = match ty {
            Ty::Mesh | Ty::Rig => mesh::load(path).map(|s| {
                let facts = Thing::Mesh(s.clone()).facts();
                match mesh::moving(path) {
                    Some(r) => {
                        let long = clock(r.len() as f32 / mesh::rig::RATE as f32);
                        Thing::Moving(r, facts.into_iter().chain([long]).collect())
                    }
                    None => Thing::Mesh(s),
                }
            }),
            Ty::Splat => splat::load(path).map(Thing::Splat),
            Ty::Motion => motion::load(path).map(Thing::Motion),
            Ty::Midi => midi::load(path).map(Thing::Midi),
            Ty::Audio => sound::load(path).map(Thing::Sound),
            Ty::Image => {
                let b = std::fs::read(path).map_err(|e| format!("读不了 {}：{e}", path.display()))?;
                return decode::open(&b).map(|i| Thing::Around(match i {
                    light::Img::Byte(i) => Around::Byte(i),
                    light::Img::Light(l) => Around::Light(l),
                }));
            }
            _ => return Thing::of_file(path),
        };
        first.or_else(|e| Thing::of_file(path).map_err(|_| e))
    }

    fn of_file(path: &Path) -> Result<Thing, String> {
        let e = ext(path);
        let e = e.as_str();
        let words = || page::load(path).map(|p| Thing::Page(Arc::new(p)));
        if e == "svg" {
            return Ok(Thing::Drawing(std::fs::read_to_string(path).map_err(|e| format!("读不了 {}：{e}", path.display()))?));
        }
        if crate::outputs::is_picture(e) {
            let img = decode::load(path)?;
            let size = format!("{} × {}", img.width(), img.height());
            return Ok(Thing::Picture(img, vec![size]));
        }
        if FONTS.contains(&e) {
            return font(path);
        }
        if DRAWN.contains(&e) || matches!(e, "usdz" | "usd" | "usdc" | "usda" | "dae") {
            // (Quick Look's page is as it is printed; the words where there is none)
            return match decode::glance(path, 1600) {
                Some(img) => Ok(Thing::Picture(img, if e == "pdf" { pages(path).into_iter().collect() } else { Vec::new() })),
                None if page::has(e) => words(),
                None => Err("没有能看的样子".into()),
            };
        }
        // (drawings of parts: a text, but nothing to look at)
        if matches!(e, "step" | "stp" | "iges" | "igs") {
            return Err("没有能看的样子".into());
        }
        if page::has(e) {
            return words();
        }
        // (whatever it is called: a text is one)
        let mut head = Vec::new();
        std::fs::File::open(path).and_then(|f| std::io::Read::read_to_end(&mut std::io::Read::take(f, 2 << 20), &mut head)).map_err(|e| e.to_string())?;
        page::of_bytes(&head).map(|p| Thing::Page(Arc::new(p))).ok_or_else(|| "没有能看的样子".into())
    }

    /// How long it moves for, or sounds (0: it stands still).
    pub fn seconds(&self) -> f32 {
        match self {
            Thing::Motion(m) => m.length() as f32,
            Thing::Moving(r, _) => (r.len().max(1) - 1) as f32 / mesh::rig::RATE as f32,
            Thing::Sound(s) => s.seconds as f32,
            _ => 0.0,
        }
    }

    /// Whether it has another side.
    pub fn turns(&self) -> bool {
        match self {
            Thing::Mesh(_) | Thing::Moving(..) | Thing::Splat(_) | Thing::Around(_) => true,
            Thing::Motion(m) => !m.flat,
            _ => false,
        }
    }

    /// Whether it has a ground of its own, as a sheet has, or stands free.
    pub fn sheet(&self) -> bool {
        !self.turns() && !matches!(self, Thing::Motion(_))
    }

    /// `t`: seconds in, for what moves.
    pub fn draw(&self, v: &View, t: f32, w: u32, h: u32) -> RgbaImage {
        match self {
            Thing::Mesh(s) => mesh::raster::render(s, v, w, h),
            // (looked at as it stands: it moves in that room, not the room with it)
            Thing::Moving(r, _) => mesh::raster::render(&r.scene(Some((t * mesh::rig::RATE as f32) as usize)), v, w, h),
            Thing::Splat(s) => splat::render(s, v, w, h),
            Thing::Motion(m) => motion::render(m, t.into(), v, w, h),
            Thing::Midi(m) => midi::render(m, w, h),
            // (long and low)
            Thing::Sound(s) => s.render(w, h.min(w / 3).max(1)),
            Thing::Drawing(s) => drawing(s, w, h).unwrap_or_else(|| RgbaImage::new(1, 1)),
            Thing::Picture(img, _) => {
                let k = (w as f32 / img.width() as f32).min(h as f32 / img.height() as f32).min(1.0);
                if k >= 1.0 {
                    return img.clone();
                }
                let to = |v: u32| ((v as f32 * k).round() as u32).max(1);
                image::imageops::resize(img, to(img.width()), to(img.height()), image::imageops::FilterType::Triangle)
            }
            Thing::Page(_) => RgbaImage::new(1, 1),
            Thing::Around(a) => a.draw(v.yaw, v.pitch, v.zoom, v.ev, w, h),
        }
    }

    /// What there is of it, in few words.
    pub fn facts(&self) -> Vec<String> {
        match self {
            Thing::Mesh(s) => {
                let mut v = vec![format!("{} 面", grouped(s.faces())), format!("{} 顶点", grouped(s.vertices()))];
                // (pictures there is no reader for: the model is drawn without them)
                if s.images.iter().any(|t| t.kind().1 == "ktx2") {
                    v.push("KTX2 贴图没画".into());
                }
                v
            }
            Thing::Moving(_, facts) | Thing::Picture(_, facts) => facts.clone(),
            Thing::Splat(s) => vec![format!("{} 个高斯", grouped(s.len()))],
            Thing::Motion(m) => {
                let mut v = vec![format!("{} 个关节", m.joints.iter().filter(|j| !j.end).count() / m.people.max(1))];
                if m.people > 1 {
                    v.insert(0, format!("{} 个人", m.people));
                }
                if m.length() > 0.0 {
                    v.push(clock(m.length() as f32));
                }
                v
            }
            Thing::Midi(m) => vec![format!("{} 个音符", grouped(m.notes.len())), clock(m.length as f32)],
            Thing::Sound(s) => s.facts(),
            Thing::Drawing(s) => fluent::svg_size(s).map(|(w, h)| format!("{} × {}", w.round(), h.round())).into_iter().collect(),
            Thing::Page(p) => p.facts(),
            Thing::Around(_) => Vec::new(),
        }
    }
}

/// How many pages a PDF says it has.
fn pages(path: &Path) -> Option<String> {
    let b = std::fs::read(path).ok()?;
    let mut at = 0;
    let mut most = 0u32;
    while let Some(i) = b.get(at..)?.windows(6).position(|w| w == b"/Count") {
        at += i + 6;
        let n: String = b[at..b.len().min(at + 12)].iter().map(|c| *c as char).skip_while(|c| c.is_whitespace()).take_while(char::is_ascii_digit).collect();
        most = most.max(n.parse().unwrap_or(0));
    }
    (most > 0).then(|| format!("{most} 页"))
}

/// A few letters in a font, and what it calls itself.
fn font(path: &Path) -> Result<Thing, String> {
    let bad = || "字体读不了".to_owned();
    let b = fonts::sfnt_bytes(&std::fs::read(path).map_err(|e| e.to_string())?).ok_or_else(bad)?;
    let lines = [("Aa", 200.0), ("ABCDEFGHIJKLMNOPQRSTUVWXYZ", 52.0), ("abcdefghijklmnopqrstuvwxyz", 52.0), ("0123456789 .,:;!?&", 52.0), ("敏捷的棕色狐狸 あいう 한국어", 52.0)];
    let made: Vec<(Vec<u8>, u32, u32)> = lines
        .iter()
        .filter_map(|(words, size)| {
            let has: String = fonts::font_runs(&b, words).into_iter().filter(|(has, _)| *has).map(|(_, w)| w).collect();
            (!has.trim().is_empty()).then(|| fonts::rasterize_sample(&b, &has, *size)).flatten()
        })
        .collect();
    let (w, h) = (made.iter().map(|m| m.1).max().ok_or_else(bad)? + 80, made.iter().map(|m| m.2 + 16).sum::<u32>() + 64);
    if w > 8192 || h > 8192 {
        return Err(bad());
    }
    let mut img = RgbaImage::from_pixel(w, h, image::Rgba([255; 4]));
    let mut y = 40;
    for (mask, mw, mh) in &made {
        for (i, v) in mask.iter().enumerate() {
            let c = 255 - (f32::from(*v) * 0.9) as u8;
            img.put_pixel(40 + i as u32 % mw, y + i as u32 / mw, image::Rgba([c, c, c, 255]));
        }
        y += mh + 16;
    }
    Ok(Thing::Picture(img, fonts::read_font_names(&b).and_then(|n| n.full_name.or(n.family)).into_iter().collect()))
}

/// A drawing at the largest size of its shape within `w` × `h`.
fn drawing(svg: &str, w: u32, h: u32) -> Option<RgbaImage> {
    let (px, w, h) = fluent::svg_image(svg, w, h)?;
    // (on paper: most are drawn in black)
    RgbaImage::from_raw(w, h, px).map(|img| mesh::raster::over(&img, [255; 3]))
}

/// The part of a picture where something is, with a little room round it.
fn trimmed(img: RgbaImage) -> RgbaImage {
    let (w, h) = img.dimensions();
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
    for (y, row) in img.rows().enumerate() {
        let mut there = row.enumerate().filter(|(_, p)| p[3] > 0).map(|(x, _)| x as u32);
        if let Some(a) = there.next() {
            let b = there.next_back().unwrap_or(a);
            (x0, x1, y0, y1) = (x0.min(a), x1.max(b + 1), y0.min(y as u32), y as u32 + 1);
        }
    }
    if x0 >= x1 {
        return img;
    }
    let room = w.max(h) / 40;
    let (x0, y0) = (x0.saturating_sub(room), y0.saturating_sub(room));
    let (x1, y1) = ((x1 + room).min(w), (y1 + room).min(h));
    image::imageops::crop_imm(&img, x0, y0, x1 - x0, y1 - y0).to_image()
}

/// What a node or a tile has of a file.
pub struct Small {
    pub img: Option<RgbaImage>,
    pub page: Option<Arc<Page>>,
    /// In a line.
    pub facts: String,
    /// The picture has a ground of its own ([`Thing::sheet`]).
    pub sheet: bool,
}

/// How a file looks, its longer side at most `side`, and what there is of it: of one that cannot be drawn its size.
pub fn small(ty: Ty, path: &Path, side: u32) -> Small {
    let size = || std::fs::metadata(path).map(|m| page::sized(m.len())).unwrap_or_default();
    let kind = ext(path).to_uppercase();
    // (in a browser it is drawn where the file is; what is written in one is read here)
    #[cfg(target_family = "wasm")]
    if !(ty == Ty::File && page::has(&ext(path))) {
        return match crate::web::glance(path, side) {
            Some((img, facts, sheet)) => Small { img: Some(img), page: None, facts, sheet },
            None => Small { img: None, page: None, facts: [kind, size()].into_iter().filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" · "), sheet: true },
        };
    }
    let plain = || Small { img: None, page: None, facts: [kind.clone(), size()].into_iter().filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" · "), sheet: true };
    if ty == Ty::Video {
        // (its first picture)
        if let Some(img) = decode::frame(path).or_else(|| decode::glance(path, side)) {
            return Small { img: Some(Thing::Picture(img, Vec::new()).draw(&View::default(), 0.0, side, side)), ..plain() };
        }
    }
    // (one with no picture in it is a sound)
    let Ok(thing) = Thing::load(if ty == Ty::Video { Ty::Audio } else { ty }, path) else { return plain() };
    let facts = thing.facts().join(" · ");
    let sheet = thing.sheet();
    let view = View::default();
    let img = match &thing {
        Thing::Page(p) => return Small { img: None, page: Some(p.clone()), facts, sheet },
        // (long and low, as a roll is)
        Thing::Midi(_) => thing.draw(&view, 0.0, side, side / 2),
        _ if sheet => thing.draw(&view, 0.0, side, side),
        _ => trimmed(thing.draw(&view, thing.seconds() * 0.4, side, side)),
    };
    if img.width() < 2 || img.height() < 2 {
        return plain();
    }
    // (a wave stands on what it is shown on)
    Small { img: Some(img), page: None, facts, sheet: sheet && !matches!(thing, Thing::Sound(_)) }
}

/// A file as a picture beside the app's other files, for an interface that shows pictures: its path, what there is of it, its words where it has some.
#[cfg(feature = "phone")]
pub fn still(ty: Ty, path: &Path, view: &View, side: u32) -> serde_json::Value {
    let s = if *view == first(ty) { Some(small(ty, path, side)) } else { None };
    let (img, facts, page) = match s {
        Some(s) => (s.img, s.facts, s.page),
        None => match Thing::load(ty, path) {
            Ok(t) => (Some(t.draw(view, 0.0, side, side)), t.facts().join(" · "), None),
            Err(_) => return serde_json::Value::Null,
        },
    };
    let to = img.and_then(|i| {
        let to = crate::outputs::next_temp(&std::env::temp_dir().join("korat-looks"), "png");
        i.save(&to).ok().map(|()| to)
    });
    serde_json::json!({"file": to, "facts": crate::phone::tr(&facts), "words": page.map(|p| p.text())})
}

/// The viewer's ways to draw a mesh.
pub const SHADES: [(&str, Shade); 4] = [("贴图", Shade::Textured), ("白模", Shade::Clay), ("法线", Shade::Normal), ("线框", Shade::Wire)];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_in_threes() {
        assert_eq!([0, 12, 999, 1000, 1234567].map(grouped), ["0", "12", "999", "1,000", "1,234,567"]);
        assert_eq!([4.25, 60.0, 125.9].map(clock), ["4.2 秒", "1:00", "2:05"]);
    }

    #[test]
    fn trims_to_what_is_there() {
        let mut img = RgbaImage::new(400, 400);
        img.put_pixel(100, 50, image::Rgba([1, 2, 3, 255]));
        img.put_pixel(299, 149, image::Rgba([1, 2, 3, 9]));
        assert_eq!(trimmed(img).dimensions(), (220, 120));
        assert_eq!(trimmed(RgbaImage::new(30, 20)).dimensions(), (30, 20));
        // (one point in a row, at the edge)
        let mut img = RgbaImage::new(40, 40);
        img.put_pixel(39, 39, image::Rgba([1, 2, 3, 255]));
        assert_eq!(trimmed(img).dimensions(), (2, 2));
    }

    /// Every file of a folder as a node has it, to look at: `KORAT_SEE=<folder> KORAT_SEE_OUT=<folder>`.
    #[test]
    #[ignore]
    fn see_a_folder() {
        let dir = |k: &str| std::path::PathBuf::from(std::env::var_os(k).unwrap());
        let mut all: Vec<_> = std::fs::read_dir(dir("KORAT_SEE")).unwrap().flatten().map(|e| e.path()).collect();
        all.sort();
        for p in all {
            let ty = crate::outputs::played(&p).or_else(|| crate::outputs::kind_of_file(&p)).unwrap_or(Ty::File);
            let began = std::time::Instant::now();
            let s = small(ty, &p, 512);
            let name = p.file_name().unwrap().to_string_lossy().into_owned();
            println!("{name}: {ty:?} | {} | {} ms{}", s.facts, began.elapsed().as_millis(), if s.img.is_none() && s.page.is_none() { format!(" | {}", Thing::load(ty, &p).err().unwrap_or_default()) } else { String::new() });
            if let Some(img) = s.img {
                mesh::raster::over(&img, [70, 72, 78]).save(dir("KORAT_SEE_OUT").join(format!("{name}.png"))).unwrap();
            }
        }
    }

    #[test]
    fn a_drawing_and_a_box() {
        let dir = std::env::temp_dir().join(format!("korat-look-{}", fastrand::u64(..)));
        std::fs::create_dir_all(&dir).unwrap();
        let svg = dir.join("a.svg");
        std::fs::write(&svg, r##"<svg xmlns="http://www.w3.org/2000/svg" width="40" height="20"><rect width="40" height="20" fill="#ff0000"/></svg>"##).unwrap();
        let s = small(Ty::File, &svg, 300);
        let img = s.img.unwrap();
        assert_eq!((img.dimensions(), img.get_pixel(150, 75).0, s.facts.as_str(), s.sheet), ((300, 150), [255, 0, 0, 255], "40 × 20", true));
        assert!(seen(Ty::File, &svg) && !seen(Ty::File, Path::new("a.step")) && seen(Ty::Mesh, Path::new("a.glb")));
        // (a square in front of who looks)
        let obj = dir.join("b.obj");
        std::fs::write(&obj, "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n").unwrap();
        let s = small(Ty::Mesh, &obj, 256);
        let img = s.img.unwrap();
        assert!(s.facts == "2 面 · 4 顶点" && !s.sheet && img.width() > 100 && img.get_pixel(img.width() / 2, img.height() / 2)[3] == 255);
        // (what cannot be drawn: its kind and its size; what is not the kind it was taken for: what it is)
        std::fs::write(dir.join("c.step"), [b'x'; 2500]).unwrap();
        let s = small(Ty::File, &dir.join("c.step"), 64);
        assert!(s.img.is_none() && s.page.is_none() && s.facts == "STEP · 2.5 KB");
        std::fs::write(dir.join("d.json"), "{\"a\": 1}").unwrap();
        assert!(small(Ty::Motion, &dir.join("d.json"), 64).page.is_some());
        let _ = std::fs::remove_dir_all(dir);
    }
}
