//! The local nodes' work, off the UI thread (ComfyUI's nodes, by and large). Every node works item by item on its
//! input lists; where two lists meet (Composite's base and overlay, say) the shorter one cycles.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use image::{GrayImage, Luma, RgbaImage};
use serde_json::Value;

use super::{Comes, Data, Def, Do, Does, Given, Params, Px, Step, Ty, W, ability, def, wired_number};
use crate::imgops;
use crate::light::Img;
use crate::ops;
use crate::pics::{self, Pic};

/// A loader's file: a picture (its bytes, a painted mask), or a video / audio file (where, a hash); Load Image's file name
/// (to say which is missing).
#[derive(Default)]
pub struct Own {
    /// Where a plugin's node has its plugin from.
    pub plugin: Option<crate::plugins::Place>,
    /// Which of its outputs have a wire, a bit each (Split Video; none said: as if all had).
    pub wired: Option<u64>,
    pub image: Option<(Arc<Vec<u8>>, Option<(u32, u32, Arc<Vec<u8>>)>)>,
    pub media: Option<(PathBuf, u64)>,
    pub file: Option<String>,
}

/// Something an output node shows.
pub enum Shown {
    /// A texture, its size, the PNG (for the viewer), the file it went to.
    Picture(Pic, (u32, u32), Arc<Vec<u8>>, Option<PathBuf>),
    Video(PathBuf),
    /// A file of another kind: a 3D model, a document, …
    File(Ty, PathBuf),
}

/// What a node made here: its outputs and (an output node) what it shows.
pub struct LocalOut {
    pub outs: Vec<Option<Data>>,
    pub shown: Vec<Shown>,
    pub texts: Vec<String>,
}

pub(super) fn str_of(p: &Params, key: &str) -> String {
    p.get(key).map(crate::form::num_text).unwrap_or_default()
}

pub(super) fn images_at(ins: &[Option<Data>], i: usize) -> Option<Vec<RgbaImage>> {
    match ins.get(i) {
        Some(Some(Data::Image(v))) => Some(v.iter().map(Px::to_rgba).collect()),
        _ => None,
    }
}

/// The same as they are: those of light as light.
pub(super) fn imgs_at(ins: &[Option<Data>], i: usize) -> Option<Vec<Img>> {
    match ins.get(i) {
        Some(Some(Data::Image(v))) => Some(v.iter().map(Px::img).collect()),
        _ => None,
    }
}

/// Whether one of an input's pictures is of light.
pub(super) fn lit_at(ins: &[Option<Data>], i: usize) -> bool {
    matches!(ins.get(i), Some(Some(Data::Image(v))) if v.iter().any(|p| p.light.is_some()))
}

pub(super) fn masks_at(ins: &[Option<Data>], i: usize) -> Option<Vec<GrayImage>> {
    match ins.get(i) {
        Some(Some(Data::Mask(v))) => Some(v.iter().map(Px::to_gray).collect()),
        _ => None,
    }
}

pub(super) fn texts_at(ins: &[Option<Data>], i: usize) -> Option<Vec<String>> {
    match ins.get(i) {
        Some(Some(Data::Text(v))) => Some(v.clone()),
        _ => None,
    }
}

pub(super) fn cyc<T>(v: &[T], k: usize) -> &T {
    &v[k % v.len()]
}

pub(super) fn image_out(v: Vec<RgbaImage>) -> Option<Data> {
    Some(Data::Image(v.into_iter().map(Px::rgba).collect()))
}

pub(super) fn imgs_out(v: Vec<Img>) -> Option<Data> {
    Some(Data::Image(v.into_iter().map(Px::of_img).collect()))
}

pub(super) fn mask_out(v: Vec<GrayImage>) -> Option<Data> {
    Some(Data::Mask(v.into_iter().map(Px::gray).collect()))
}

/// A mask that goes with a picture of w x h: it has its size. A mask is data of its own, and is not brought to another size behind the user's back: Resize does that.
pub(super) fn matching(m: &GrayImage, (w, h): (u32, u32)) -> Result<GrayImage, String> {
    let (mw, mh) = m.dimensions();
    if (mw, mh) == (w, h) { Ok(m.clone()) } else { Err(format!("遮罩是 {mw} × {mh}，图像是 {w} × {h}：先用「缩放」改成一样大")) }
}

/// A mask the size of a picture.
pub(super) fn fitted(m: &GrayImage, w: u32, h: u32) -> GrayImage {
    if m.dimensions() == (w, h) { m.clone() } else { ops::fit_mask(m, w, h) }
}

/// A mask put through a picture's operation (as the red channel).
pub(super) fn via_rgba(m: &GrayImage, f: impl Fn(&RgbaImage) -> RgbaImage) -> GrayImage {
    let rgba = RgbaImage::from_fn(m.width(), m.height(), |x, y| {
        let v = m[(x, y)][0];
        image::Rgba([v, v, v, 255])
    });
    let out = f(&rgba);
    GrayImage::from_fn(out.width(), out.height(), |x, y| Luma([out[(x, y)][0]]))
}

/// A picture to show on a node: a texture and the PNG.
pub(super) fn picture(img: &RgbaImage, file: Option<PathBuf>, png: Option<Vec<u8>>) -> Shown {
    let (w, h) = img.dimensions();
    let png = png.unwrap_or_else(|| imgops::png_rgba(w, h, img.as_raw()));
    let pic = pics::of_rgba(img.clone(), pics::FULL, None);
    Shown::Picture(pic, (w, h), Arc::new(png), file)
}

/// Where a run's files go: Save's (`outputs/`) and what is only shown (`temp/`).
pub struct Dirs {
    pub outputs: PathBuf,
    pub temp: PathBuf,
    pub inputs: PathBuf,
    /// What the files that are kept or shown remember of how they were made ([`crate::origin`]).
    pub origin: Option<Arc<str>>,
}

impl Dirs {
    pub(super) fn mark(&self, path: &Path) {
        if let Some(text) = &self.origin {
            crate::origin::mark(path, text);
        }
    }
}

/// The numbers and texts wired into a node's widgets: lists, as everything that flows. Item `k` of a run takes the
/// `k`-th of each (the shorter ones cycle).
pub struct Nums<'a> {
    /// What the node or the ability is made of.
    pub(super) d: &'a Def,
    p: &'a Params,
    wired: Vec<(&'static str, Vec<Value>)>,
}

impl<'a> Nums<'a> {
    pub fn of(d: &'a Def, p: &'a Params, ins: &[Option<Data>]) -> Result<Nums<'a>, String> {
        let mut wired = Vec::new();
        for (i, s) in d.inputs.iter().enumerate() {
            let Some(key) = s.widget else { continue };
            let Some(w) = d.widgets.iter().find(|w| w.key() == key) else { continue };
            match ins.get(i) {
                Some(Some(Data::Number(v))) => wired.push((key, v.iter().map(|x| wired_number(w, *x).map(|x| serde_json::json!(x))).collect::<Result<Vec<_>, _>>()?)),
                Some(Some(Data::Text(v))) if s.socket => {
                    // (a choice wired in: one of the widget's)
                    if let W::Combo { src: super::Src::Fixed(choices), .. } = w
                        && let Some(bad) = v.iter().find(|t| !choices.contains(&t.as_str()))
                    {
                        return Err(format!("「{}」没有「{bad}」这一项", w.label()));
                    }
                    wired.push((key, v.iter().map(|t| Value::String(t.clone())).collect()))
                }
                Some(Some(Data::Bool(v))) if s.socket => wired.push((key, v.iter().map(|b| Value::Bool(*b)).collect())),
                _ => {}
            }
        }
        Ok(Nums { d, p, wired })
    }

    /// How many items the numbers make (0: none is wired).
    pub fn len(&self) -> usize {
        self.wired.iter().map(|(_, v)| v.len()).max().unwrap_or(0)
    }

    /// The widgets' values for item `k`.
    pub fn params(&self, k: usize) -> Params {
        let mut p = self.p.clone();
        for (key, v) in &self.wired {
            if !v.is_empty() {
                p.insert((*key).to_owned(), cyc(v, k).clone());
            }
        }
        p
    }
}

pub(super) fn num_of(p: &Params, k: &str) -> f64 {
    p.get(k).and_then(Value::as_f64).unwrap_or(0.0)
}

/// What an ability is given by a step of a node: its own inputs and options, from the node's of the same names or as the step says.
fn given(d: &Def, step: &Step, sig: &Def, p: &Params, ins: &[Option<Data>], made: &[Vec<Option<Data>>]) -> (Params, Vec<Option<Data>>) {
    let from = |c: Option<Comes>| match c? {
        Comes::In(i) => ins.get(i)?.clone(),
        Comes::Step(k, o) => made.get(k)?.get(o)?.clone(),
    };
    // (the option of the node that an option of the ability has its value from)
    let option = |k: &'static str| match step.with.iter().find(|x| x.0 == k).map(|x| x.1) {
        Some(Given::Option(o)) => Some(o),
        Some(Given::Fixed(_)) => None,
        None => d.widget(k).map(|_| k),
    };
    let value = |w: &W| match step.with.iter().find(|x| x.0 == w.key()).map(|x| x.1) {
        Some(Given::Fixed(v)) => v.clone(),
        _ => option(w.key()).and_then(|o| p.get(o)).filter(|v| !v.is_null()).cloned().unwrap_or_else(|| w.default_value()),
    };
    let params = sig.widgets.iter().map(|w| (w.key().to_owned(), value(w))).collect();
    let one = |(i, s): (usize, &super::SlotDef)| {
        let own = step.ins.get(i).copied().flatten();
        match s.widget {
            Some(w) => option(w).and_then(|o| d.inputs.iter().position(|s| s.widget == Some(o))).and_then(|port| ins.get(port)?.clone()).or_else(|| from(own)),
            None => from(own),
        }
    };
    (params, sig.inputs.iter().enumerate().map(one).collect())
}

/// Runs what a node does on this machine.
#[cfg(test)]
pub fn run_node(d: &Def, p: &Params, ins: &[Option<Data>], own: Own, dirs: &Dirs) -> Result<LocalOut, String> {
    run_steps(d, p, ins, own, dirs).map(|r| r.0)
}

/// What each step of a node made, all of it, by the ability's outputs.
pub type Steps = Vec<Vec<Option<Data>>>;

/// What the functions of a plugin's node work with, by name: what came in, what they hand to each other, what they gave. Each of them sees the latest
/// there is under every name, wherever it runs.
#[derive(Clone, Debug, Default)]
pub struct Table {
    now: BTreeMap<&'static str, Data>,
    /// by a function, not only come in
    given: BTreeMap<&'static str, Data>,
}

impl Table {
    /// Of a node whose inputs are these.
    pub fn of(d: &Def, ins: &[Option<Data>]) -> Table {
        let now = d.inputs.iter().zip(ins).filter_map(|(s, x)| Some((s.key, x.clone()?))).collect();
        Table { now, given: BTreeMap::new() }
    }

    pub fn now(&self, name: &str) -> Option<&Data> {
        self.now.get(name)
    }

    /// A function gave this. An empty list takes nothing's place.
    pub fn put(&mut self, name: &'static str, x: Data) {
        if x.len() > 0 {
            self.now.insert(name, x.clone());
            self.given.insert(name, x);
        } else {
            self.given.entry(name).or_insert(x);
        }
    }

    /// What the function on the backend is sent: the node's inputs, then what is between ([`super::remote::build`]). Of what comes from files it has
    /// pictures, masks and texts.
    pub fn for_backend(&self, d: &Def) -> Vec<Option<Data>> {
        d.inputs.iter().chain(&d.between).map(|s| self.now(s.key).filter(|x| s.widget.is_some() || matches!(x, Data::Image(_) | Data::Mask(_) | Data::Text(_))).cloned()).collect()
    }

    /// What the function on the backend gave: the node's outputs, then what is between.
    pub fn back(&mut self, d: &Def, outs: Vec<Option<Data>>) {
        for (s, x) in d.outputs.iter().chain(&d.between).zip(outs) {
            if let Some(x) = x {
                self.put(super::library::out_key(s.key), x);
            }
        }
    }

    /// The node's outputs, as the functions gave them.
    pub fn outs(&self, d: &Def) -> Vec<Option<Data>> {
        d.outputs.iter().map(|s| self.given.get(super::library::out_key(s.key)).cloned()).collect()
    }
}

/// A plugin's functions from step `from` on, as far as they run here: up to the one on the backend, or to the end.
#[cfg(not(target_family = "wasm"))]
pub fn functions(d: &Def, from: usize, p: &Params, ins: &[Option<Data>], mut table: Table, place: &crate::plugins::Place, dirs: &Dirs) -> Result<Table, String> {
    for step in d.steps.iter().skip(from) {
        let Does::Plugin(f) = step.does else { break };
        crate::plugins::run(place, f, d, p, ins, &mut table, dirs)?;
    }
    Ok(table)
}

/// Runs what a node does here: its steps one after the other, up to one that is somebody else's. What the last of them gave (its outputs in the node's
/// order), what each did (for [`handed_on`]), and, of a plugin's node, what its functions have now.
pub fn run_steps(d: &Def, p: &Params, ins: &[Option<Data>], own: Own, dirs: &Dirs) -> Result<(LocalOut, Steps, Option<Table>), String> {
    // (what is wrong with a value that is wired in is said in the node's words, not in the ability's)
    Nums::of(d, p, ins)?;
    let mut made = Steps::new();
    let mut last = LocalOut { outs: Vec::new(), shown: Vec::new(), texts: Vec::new() };
    #[cfg(not(target_family = "wasm"))]
    let place = own.plugin.clone();
    let mut own = Some(own);
    for (_k, step) in d.steps.iter().enumerate() {
        #[cfg(not(target_family = "wasm"))]
        if d.functions().next().is_some() && !matches!(step.does, Does::App(_)) {
            let place = place.as_ref().ok_or("no place to have plugins from")?;
            let ins = handed_on(step, ins, &made);
            let table = functions(d, _k, p, &ins, Table::of(d, &ins), place, dirs)?;
            last.outs = table.outs(d);
            return Ok((last, made, Some(table)));
        }
        let Does::App(does) = step.does else { break };
        let own = own.take().unwrap_or_default();
        let mut out = if def(does).written.is_some() {
            // (its inputs are what the node's user wrote)
            run_as(does, d, p, ins, own, dirs)?
        } else {
            let (p, ins) = given(d, step, def(does), p, ins, &made);
            run_local(does, &p, &ins, own, dirs)?
        };
        made.push(out.outs.clone());
        out.outs = step.outs.iter().map(|o| out.outs.get(*o).cloned().flatten()).collect();
        last = out;
    }
    Ok((last, made, None))
}

/// What goes into the backend's step of a node that does something here first: the node's inputs, with what the steps before made.
pub fn handed_on(step: &Step, ins: &[Option<Data>], made: &Steps) -> Vec<Option<Data>> {
    let one = |(i, own): (usize, &Option<Data>)| match step.ins.get(i).copied().flatten() {
        Some(Comes::Step(k, o)) => made.get(k).and_then(|m| m.get(o)).cloned().flatten(),
        _ => own.clone(),
    };
    ins.iter().enumerate().map(one).collect()
}

/// The inputs of a node that are made only when it picks them.
pub fn lazy_ports(d: &Def) -> Vec<usize> {
    let Some((a, step)) = d.ability().and_then(|a| ability::of(a.0)).zip(d.steps.first()) else { return Vec::new() };
    a.lazy.iter().filter_map(|i| if let Some(Comes::In(p)) = step.ins.get(*i).copied().flatten() { Some(p) } else { None }).collect()
}

/// Which of them it picks, by what came into the others.
pub fn picked_ports(d: &Def, p: &Params, eager: &[Option<Data>], wired: &dyn Fn(usize) -> bool) -> Result<Vec<usize>, String> {
    let (Some(a), Some(step)) = (d.ability(), d.steps.first()) else { return Ok(Vec::new()) };
    let port = |i: usize| if let Some(Comes::In(p)) = step.ins.get(i).copied().flatten() { Some(p) } else { None };
    let (p, ins) = given(d, step, def(a), p, eager, &[]);
    Ok(super::more::picked_ports(a, &p, &ins, &|i| port(i).is_some_and(wired))?.into_iter().filter_map(port).collect())
}

/// Runs an ability with its own options and inputs.
pub fn run_local(op: Do, p: &Params, ins: &[Option<Data>], own: Own, dirs: &Dirs) -> Result<LocalOut, String> {
    run_as(op, def(op), p, ins, own, dirs)
}

fn run_as(op: Do, d: &Def, p: &Params, ins: &[Option<Data>], own: Own, dirs: &Dirs) -> Result<LocalOut, String> {
    let nums = Nums::of(d, p, ins)?;
    let p = &nums.params(0);
    let s = |k: &str| str_of(p, k);
    let outs = match op {
        Do::LoadImage => {
            let Some((bytes, painted)) = own.image else {
                return Err(match own.file.filter(|f| !f.is_empty()) {
                    Some(f) => format!("读不了 {f}（不在输入文件夹里了？）"),
                    None if cfg!(feature = "phone") => "还没有图".into(),
                    None => "还没有图：点上传，或把图片拖进来、⌘V".into(),
                });
            };
            // (a PDF: a picture a page, a mask painted on the first one over each)
            let imgs = if crate::pdf::is(&bytes) { crate::pdf::pages(&bytes, &s("pdf_pages"))?.into_iter().map(Img::Byte).collect() } else { vec![crate::decode::open(&bytes)?] };
            let painted = painted.and_then(|(mw, mh, px)| GrayImage::from_raw(mw, mh, px.to_vec()));
            let mask = |img: &Img| {
                let (w, h) = img.size();
                match (&painted, img) {
                    (Some(m), _) => fitted(m, w, h),
                    // (as ComfyUI: where the picture is see-through is masked)
                    (None, Img::Byte(i)) => GrayImage::from_fn(w, h, |x, y| Luma([255 - i.get_pixel(x, y)[3]])),
                    (None, Img::Light(l)) => GrayImage::from_fn(w, h, |x, y| Luma([255 - (l.img[(x, y)][3] * 255.0).round() as u8])),
                }
            };
            let masks = imgs.iter().map(mask).collect();
            vec![imgs_out(imgs), mask_out(masks)]
        }
        Do::LoadVideo | Do::LoadAudio | Do::LoadMesh | Do::Load3d | Do::LoadFile => {
            let Some((path, hash)) = own.media else {
                return Err(if cfg!(feature = "phone") { "还没有文件" } else { "还没有文件：点上传，或拖进来" }.into());
            };
            if !path.exists() {
                return Err(format!("找不到 {}", path.display()));
            }
            if op == Do::Load3d {
                return Ok(LocalOut { outs: super::n_mesh::apart(&[(path, hash)], dirs)?, shown: Vec::new(), texts: Vec::new() });
            }
            vec![Some(match op {
                Do::LoadVideo => Data::Video(vec![(path, hash)]),
                Do::LoadAudio => Data::Audio(vec![(path, hash)]),
                Do::LoadMesh => Data::Files(Ty::Mesh, vec![(path, hash)]),
                _ => Data::Files(crate::outputs::kind_of_file(&path).unwrap_or(Ty::File), vec![(path, hash)]),
            })]
        }
        Do::Preview => {
            // (one input of any kind: shown as what it is, and what is only in the backend in words)
            let slots = match ins.first().cloned().flatten() {
                Some(d @ Data::Image(_)) => vec![Some(d), None, None, None],
                Some(d @ Data::Mask(_)) => vec![None, Some(d), None, None],
                Some(Data::Files(t, v)) => {
                    let (t, v) = opened(t, v, dirs);
                    vec![None, None, Some(Data::Files(t, v)), None]
                }
                Some(d @ (Data::Video(_) | Data::Audio(_))) => vec![None, None, Some(d), None],
                Some(d @ Data::Text(_)) => vec![None, None, None, Some(d)],
                Some(d) => vec![None, None, None, Some(Data::Text(d.words()))],
                None => return Err("什么都没接进来".into()),
            };
            return show(&slots, dirs);
        }
        Do::SaveAny => return super::n_save::save(&nums, ins, dirs),
        Do::LoadFolder => return super::n_save::load_folder(&dirs.inputs, &s("folder")),
        Do::VideoSplit => return super::n_media::split_video(&nums, ins, own.wired, dirs),
        _ => return super::more::run(op, p, &nums, ins, dirs),
    };
    Ok(LocalOut { outs, shown: Vec::new(), texts: Vec::new() })
}

/// A colour written #RRGGBB (or #RGB; the # may be left out).
pub(super) fn parse_color(s: &str) -> Result<[u8; 3], String> {
    let h = s.trim().trim_start_matches('#');
    let bad = || format!("颜色「{s}」看不懂：写成 #RRGGBB");
    let digits: Vec<u8> = h.chars().map(|c| c.to_digit(16).map(|d| d as u8)).collect::<Option<_>>().ok_or_else(bad)?;
    match digits.as_slice() {
        [] => Ok([0, 0, 0]),
        [r, g, b] => Ok([r * 17, g * 17, b * 17]),
        [r1, r2, g1, g2, b1, b2] => Ok([r1 * 16 + r2, g1 * 16 + g2, b1 * 16 + b2]),
        _ => Err(bad()),
    }
}

/// Preview shows what comes in (pictures, masks as grey ones, videos, audio or files, text: the inputs in that order). Its pictures go to
/// the temp folder (emptied at start), as ComfyUI's.
pub(super) fn show(ins: &[Option<Data>], dirs: &Dirs) -> Result<LocalOut, String> {
    let mut shown = Vec::new();
    let mut pictures: Vec<Img> = imgs_at(ins, 0).unwrap_or_default();
    pictures.extend(masks_at(ins, 1).unwrap_or_default().iter().map(ops::mask_to_image).map(Img::Byte));
    let (kind, files): (Option<Ty>, Vec<PathBuf>) = match ins.get(2) {
        Some(Some(Data::Video(v) | Data::Audio(v))) => (None, v.iter().map(|(p, _)| p.clone()).collect()),
        Some(Some(Data::Files(t, v))) => (Some(*t), v.iter().map(|(p, _)| p.clone()).collect()),
        _ => (None, Vec::new()),
    };
    let texts = texts_at(ins, 3).unwrap_or_default();
    if pictures.is_empty() && files.is_empty() && texts.is_empty() {
        return Err("什么都没接进来".into());
    }
    for img in pictures {
        // (one of light: its file has all of it, for the viewer and to be kept)
        let img = match img {
            Img::Light(l) => {
                let path = crate::outputs::next_temp(&dirs.temp, "exr");
                let kept = l.exr(false).is_ok_and(|b| std::fs::write(&path, b).is_ok());
                shown.push(picture(&l.look(0.0), kept.then_some(path), None));
                continue;
            }
            Img::Byte(i) => i,
        };
        let (w, h) = img.dimensions();
        let png = crate::origin::with(imgops::png_rgba(w, h, img.as_raw()), dirs.origin.as_deref());
        let path = crate::outputs::next_temp(&dirs.temp, "png");
        let kept = std::fs::write(&path, &png).is_ok();
        shown.push(picture(&img, kept.then_some(path), Some(png)));
    }
    for path in files {
        // (files of any kind may be several together: each as what it is)
        if kind == Some(Ty::File)
            && crate::app::is_image(&path)
            && let Ok(img) = crate::decode::load(&path)
        {
            shown.push(picture(&img, Some(path), None));
            continue;
        }
        shown.push(match kind.map(|t| if t == Ty::File { crate::outputs::played(&path).or_else(|| crate::outputs::kind_of_file(&path)).unwrap_or(t) } else { t }) {
            None | Some(Ty::Video) => Shown::Video(path),
            Some(t) => Shown::File(t, path),
        });
    }
    Ok(LocalOut { outs: Vec::new(), shown, texts })
}

/// Files as a preview shows them: a ZIP of several things of one kind (pictures, sounds, models) as those.
fn opened(t: Ty, files: Vec<(PathBuf, u64)>, dirs: &Dirs) -> (Ty, Vec<(PathBuf, u64)>) {
    const MOST: usize = 64;
    if t != Ty::File {
        return (t, files);
    }
    let mut out = Vec::new();
    for (path, hash) in files {
        let inside = (path.extension().is_some_and(|e| e.eq_ignore_ascii_case("zip"))).then(|| unzipped(&path, dirs, MOST)).flatten();
        match inside {
            Some(v) => out.extend(v.into_iter().map(|p| (p, 0))),
            None => out.push((path, hash)),
        }
    }
    (t, out)
}

/// What is in a ZIP, put into the temp folder, where it is all of one kind (what lies beside it aside).
fn unzipped(path: &Path, dirs: &Dirs, most: usize) -> Option<Vec<PathBuf>> {
    use crate::mesh::zip;
    let kind = |name: &str| {
        let ext = name.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase()).unwrap_or_default();
        let p = PathBuf::from(format!("a.{ext}"));
        if crate::outputs::IMAGE.contains(&ext.as_str()) { Some(Ty::Image) } else { crate::outputs::played(&p).or_else(|| crate::outputs::kind_of_file(&p)) }.map(|t| (t, if t == Ty::File { ext.clone() } else { String::new() }))
    };
    let b = std::fs::read(path).ok()?;
    let list: Vec<zip::Entry> = zip::list(&b).ok()?.into_iter().filter(|e| !e.name.starts_with("__MACOSX") && !e.name.rsplit('/').next().is_some_and(|n| n.starts_with('.'))).collect();
    let first = kind(&list.first()?.name)?;
    if list.len() > most || list.iter().map(|e| e.size).sum::<u64>() > 1 << 30 || !list.iter().all(|e| kind(&e.name).as_ref() == Some(&first)) {
        return None;
    }
    let mut out = Vec::new();
    for e in list {
        let to = crate::outputs::next_temp(&dirs.temp, &e.name.rsplit_once('.')?.1.to_ascii_lowercase());
        std::fs::write(&to, e.unpack().ok()?).ok()?;
        out.push(to);
    }
    Some(out)
}

// ---------------------------------------------------------------- video (ffmpeg)

/// ffmpeg on this machine (an app started from the Dock does not have the shell's PATH: Homebrew's places too).
pub fn ffmpeg() -> Option<PathBuf> {
    let mut places: Vec<PathBuf> = std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect()).unwrap_or_default();
    places.extend(["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"].map(PathBuf::from));
    let name = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    places.into_iter().map(|d| d.join(name)).find(|p| p.is_file())
}
