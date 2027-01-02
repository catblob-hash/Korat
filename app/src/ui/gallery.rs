//! The viewer: one picture over the window, at the window's size or its own, or a file looked at as one (`look3d`);
//! ← → go through what the tab's nodes show.

use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;

use super::{el::*, look3d};
use fluent::theme::*;
use fluent::ui::Key;
use serde_json::Value;

use crate::app::{App, ViewTarget};
use crate::graph::Ty;
use crate::pics::{self, Pic, Spot};

use crate::{jobs, light, look, outputs, pano};

use super::assets::{self, Look};
use super::expose;
use super::widgets::{E, fit, photo_tool};

/// Files the viewer goes through by themselves, whatever the nodes show: what a run made. One at a time is read.
pub struct Files {
    list: Vec<PathBuf>,
    at: usize,
    /// What the viewer has of them; its picture goes when another is shown.
    shows: Option<ViewTarget>,
}

/// What a file is for the viewer: a kind of its own, or (`None`) a picture.
fn kind(path: &Path) -> Option<Ty> {
    if light::is_named(path) {
        return None;
    }
    outputs::played(path).or_else(|| outputs::kind_of_file(path))
}

/// Shows files, the first of them first; one that is not looked at here opens in its program.
pub fn open_files(app: &mut App, files: Vec<PathBuf>) {
    let here = |f: &PathBuf| kind(f).is_none_or(|t| t == Ty::Video || look::seen(t, f));
    let list: Vec<PathBuf> = files.iter().filter(|f| here(f) && f.exists()).cloned().collect();
    if list.is_empty() {
        match files.first() {
            Some(f) if f.exists() => jobs::open_path(f),
            _ => toast_error(crate::i18n::tr("文件不在了")),
        }
        return;
    }
    leave_files(app);
    app.viewing = Some(Files { list, at: 0, shows: None });
    show_file(app);
}

/// Puts the file it is at in the viewer: a picture once it is read, until then what was there stays.
fn show_file(app: &mut App) {
    let Some((path, at)) = app.viewing.as_ref().and_then(|v| Some((v.list.get(v.at)?.clone(), v.at))) else { return };
    if let Some(ty) = kind(&path) {
        now_shows(app, ViewTarget::File(ty, path));
        return;
    }
    app.spawn(move |task| {
        let read = std::fs::read(&path).ok().and_then(|bytes| Some((pics::texture(&bytes, pics::FULL).ok()?, bytes)));
        task.post(move |app| {
            let Some(((pic, natural), bytes)) = read else {
                toast_error(crate::i18n::tr("这个文件打不开"));
                return;
            };
            // (closed, or gone on to another meanwhile)
            if !app.viewing.as_ref().is_some_and(|v| v.at == at && v.list.get(at) == Some(&path)) {
                pic.release();
                return;
            }
            let job = app.next_key();
            app.jobs.insert(job, crate::app::Job { state: "done".into(), image: Some(pic), natural: Some(natural), bytes: Some(Arc::new(bytes)), file: Some(path), ..crate::app::Job::default() });
            now_shows(app, ViewTarget::Job(job));
        });
    });
}

fn now_shows(app: &mut App, target: ViewTarget) {
    let old = app.viewing.as_mut().and_then(|v| v.shows.replace(target.clone()));
    app.viewer = Some(target);
    forget(app, old);
    repaint();
}

/// Lets go of a picture that was read for the viewer.
fn forget(app: &mut App, target: Option<ViewTarget>) {
    if let Some(ViewTarget::Job(id)) = target
        && let Some(p) = app.jobs.remove(&id).and_then(|j| j.image)
    {
        p.release();
    }
}

fn leave_files(app: &mut App) {
    let old = app.viewing.take().and_then(|v| v.shows);
    forget(app, old);
}

/// Which of how many the viewer is at: of the files it goes through, else of what the tab's nodes show.
fn place(app: &App, target: &ViewTarget) -> Option<(usize, usize)> {
    let (at, n) = match &app.viewing {
        Some(v) => (v.at, v.list.len()),
        None => {
            let list = siblings(app);
            // (one opened by itself, a loader's file, stands alone)
            (list.iter().position(|t| t == target)?, list.len())
        }
    };
    (n > 1).then_some((at, n))
}

/// Every picture (and file looked at as one) the tab's nodes show, in the order of the nodes.
fn siblings(app: &App) -> Vec<ViewTarget> {
    app.graph.nodes.iter().flat_map(|n| n.shown.iter()).filter(|id| app.jobs.get(*id).is_some_and(seen)).map(|id| ViewTarget::Job(*id)).collect()
}

/// Whether what a job made is looked at here.
pub fn seen(j: &crate::app::Job) -> bool {
    j.image.is_some() || matches!((j.kind, &j.file), (Some(t), Some(f)) if look::seen(t, f))
}

enum Face {
    /// And its natural size.
    Picture(Pic, (f32, f32)),
    File(Ty, PathBuf),
}

struct Shown {
    face: Face,
    bytes: Option<Arc<Vec<u8>>>,
    params: Value,
    name: String,
    path: Option<PathBuf>,
}

fn shown(app: &App, target: &ViewTarget) -> Option<Shown> {
    let named = |f: &Path| f.file_name().map(|n| n.to_string_lossy().into_owned());
    let job = match target {
        ViewTarget::Job(id) => app.jobs.get(id)?,
        ViewTarget::File(ty, path) => return Some(Shown { face: Face::File(*ty, path.clone()), bytes: None, params: Value::Null, name: named(path)?, path: Some(path.clone()) }),
    };
    let face = match (job.image, job.kind, &job.file) {
        (Some(pic), ..) => Face::Picture(pic, job.natural.map_or((pic.w as f32, pic.h as f32), |(w, h)| (w as f32, h as f32))),
        (None, Some(t), Some(f)) if look::seen(t, f) => Face::File(t, f.clone()),
        _ => return None,
    };
    let name = job.file.as_deref().and_then(named).unwrap_or_else(|| "korat.png".into());
    Some(Shown { face, bytes: job.bytes.clone(), params: job.params.clone(), name, path: job.file.clone() })
}

fn step(app: &mut App, by: isize) {
    let Some(target) = app.viewer.clone() else {
        return;
    };
    let Some((at, n)) = place(app, &target) else { return };
    let Some(next) = at.checked_add_signed(by).filter(|k| *k < n) else { return };
    if let Some(v) = &mut app.viewing {
        v.at = next;
        show_file(app);
        return;
    }
    app.viewer = Some(siblings(app)[next].clone());
    repaint();
}

fn close_viewer(app: &mut App) {
    app.viewer = None;
    leave_files(app);
    repaint();
}

/// What a generation's parameters say, in a line.
fn facts(params: &Value) -> Vec<String> {
    let mut out = Vec::new();
    let get = |k: &str| crate::form::num_text(&params[k]);
    if !get("model").is_empty() {
        out.push(get("model"));
    }
    match (params["input_width"].as_u64(), params["input_height"].as_u64(), params["width"].as_u64(), params["height"].as_u64()) {
        (Some(iw), Some(ih), Some(w), Some(h)) => out.push(format!("{iw}×{ih} → {w}×{h}")),
        (_, _, Some(w), Some(h)) => out.push(format!("{w}×{h}")),
        _ => {}
    }
    if !get("seed").is_empty() {
        out.push(format!("种子 {}", get("seed")));
    }
    // (0: the model's own number)
    if !matches!(get("steps").as_str(), "" | "0") {
        out.push(format!("{} 步", get("steps")));
    }
    if !get("cfg").is_empty() {
        out.push(format!("CFG {}", get("cfg")));
    }
    if !get("sampler").is_empty() {
        let scheduler = get("scheduler");
        out.push(if scheduler.is_empty() { get("sampler") } else { format!("{} / {scheduler}", get("sampler")) });
    }
    if let Some(ms) = params["total_ms"].as_u64() {
        out.push(format!("{:.1} 秒", ms as f64 / 1000.0));
    }
    out
}

/// A video's first picture, as large as there is room for: a press plays it, in its program.
fn film(path: &Path) -> E {
    let (file, open) = (path.to_path_buf(), path.to_path_buf());
    custom::<App>(move |app, ui, r| match assets::look(app, &file) {
        Look::Ready(p, ..) => {
            let (w, h) = fit((p.w as f32, p.h as f32), r.w, r.h);
            pics::draw(ui, p, fluent::rect(r.x + (r.w - w) * 0.5, r.y + (r.h - h) * 0.5, w, h), 4.0, 1.0, Spot::Big);
            assets::played(ui, r.x + r.w * 0.5, r.y + r.h * 0.5, 2.0);
        }
        Look::Loading => {}
        _ => ui.named_icon("MonitorPlay", r.x + r.w * 0.5, r.y + r.h * 0.5, 48.0, Color::argb(0xB3FFFFFF), 0.0),
    })
    .key("korat-viewer-film")
    .w_full()
    .h_full()
    .role(Role::Button)
    .aria_label(crate::i18n::tr("播放").to_string())
    .on_click(move |_: &mut App| jobs::open_path(&open))
}

pub fn viewer(app: &mut App) -> Option<E> {
    // (something else was put in it: the files are left)
    if app.viewing.as_ref().is_some_and(|v| v.shows.is_some() && v.shows != app.viewer) {
        leave_files(app);
    }
    let view = app.viewer.clone().map(|t| (shown(app, &t), t));
    // (a picture twice as wide as high may be all that is around one point: looked at from there, it is on the stage too)
    let wide = match &view {
        Some((Some(Shown { face: Face::Picture(_, (w, h)), path: Some(p), .. }), _)) if pano::is(*w as u32, *h as u32) => Some(p.clone()),
        _ => None,
    };
    let around = wide.clone().filter(|_| expose::within());
    if around.is_none() && !matches!(&view, Some((Some(Shown { face: Face::File(ty, _), .. }), _)) if *ty != Ty::Video) {
        look3d::leave();
    }
    let lit = view.as_ref().and_then(|(s, _)| s.as_ref()).filter(|s| matches!(s.face, Face::Picture(..))).and_then(|s| s.path.clone()).filter(|p| light::is_named(p));
    expose::only(lit.as_deref());
    let (view, target) = view?;
    let Some(view) = view else {
        app.viewer = None;
        return None;
    };
    let at = place(app, &target);
    let video = matches!(view.face, Face::File(Ty::Video, _));
    let zoomed = use_state("korat-viewer-zoom", || false);
    let zoom = zoomed.get() && around.is_none() && matches!(view.face, Face::Picture(..));
    let white = Color::rgb(0xFFFFFF);
    let dim = Color::argb(0xB3FFFFFF);
    let (win_w, win_h) = window_size();
    let top_h = 44.0;
    let bottom_h = 84.0;
    let room = (win_w - 120.0, win_h - top_h - bottom_h - 16.0);
    let flip = zoomed.clone();
    // (the stage first: its bar tells of the file it has)
    let picture: E = match &view.face {
        Face::Picture(..) if let Some(path) = &around => {
            let stage = look3d::stage(app, Ty::Image, path);
            look3d::expose(expose::stops(path));
            stage
        }
        Face::Picture(pic, natural) => {
            let (w, h) = if zoom { (natural.0.min(room.0.max(1.0) * 4.0), natural.1.min(room.1.max(1.0) * 4.0)) } else { fit(*natural, room.0.max(64.0), room.1.max(64.0)) };
            let pic = lit.as_ref().map_or(*pic, |p| expose::picture(app, p, *pic));
            custom::<App>(move |_, ui, r| pics::draw(ui, pic, r, 4.0, 1.0, Spot::Big)).size(w, h)
        }
        Face::File(Ty::Video, path) => film(path),
        Face::File(ty, path) => look3d::stage(app, *ty, path),
    };
    let mut tools = match &view.face {
        Face::Picture(..) if around.is_some() => look3d::tools(),
        Face::Picture(..) => vec![photo_tool("korat-viewer-zoom", if zoom { "Shrink" } else { "ZoomIn" }, if zoom { "适应窗口" } else { "原始大小" }).on_click(move |_| {
            flip.update(|z| *z = !*z);
            repaint();
        })],
        Face::File(..) if video => Vec::new(),
        Face::File(..) => look3d::tools(),
    };
    if wide.is_some() {
        let on = expose::within();
        tools.insert(0, photo_tool("korat-viewer-around", if on { "Image" } else { "Globe" }, if on { "整张图" } else { "全景环视" }).on_click(move |_: &mut App| expose::look_within(!on)));
    }
    if let Some(path) = &lit {
        tools.insert(0, expose::tools(path));
    }
    let top = row()
        .w_full()
        .h(top_h)
        .shrink0()
        .pl(super::lights_w() + 8.0)
        .pr(12.0)
        .gap(10.0)
        .items_center()
        .children(at.map(|(at, n)| text(format!("{} / {n}", at + 1)).ty(CAPTION_STRONG).color(dim).nowrap()))
        .child(raw_text(view.name.clone()).ty(MONO_SMALL).color(dim).ellipsis().flex1().min_w(0.0))
        .children(tools)
        .child(photo_tool("korat-viewer-close", "X", "关闭（Esc）").on_click(close_viewer));
    let mut stage = row().key("korat-viewer-stage").flex1().min_h(0.0).w_full().center().clip();
    stage = if zoom { stage.child(col().key("korat-viewer-scroll").w_full().h_full().scroll_y().child(row().w_full().justify_center().py(8.0).child(picture))) } else { stage.child(picture) };
    if at.is_some_and(|(at, _)| at > 0) {
        stage = stage.child(row().absolute().left(16.0).top(0.0).bottom(0.0).items_center().child(photo_tool("korat-viewer-prev", "ChevronLeft", "上一张（←）").on_click(|app: &mut App| step(app, -1))));
    }
    if at.is_some_and(|(at, n)| at + 1 < n) {
        stage = stage.child(row().absolute().right(16.0).top(0.0).bottom(0.0).items_center().child(photo_tool("korat-viewer-next", "ChevronRight", "下一张（→）").on_click(|app: &mut App| step(app, 1))));
    }
    let prompt = view.params["prompt"].as_str().unwrap_or("").to_owned();
    let mut words = col().flex1().min_w(0.0).gap(4.0);
    if !prompt.is_empty() {
        words = words.child(raw_text(prompt).ty(BODY_SMALL).color(white).selectable().max_h(40.0).clip());
    }
    let mut told = facts(&view.params);
    if matches!(view.face, Face::File(..)) && !video {
        told.extend(look3d::facts());
    }
    if lit.is_some() {
        told.push("HDR".into());
    }
    words = words.child(text(told.join(" · ")).ty(FINE).color(dim).selectable());
    let action = |key: &'static str, name: &'static str, label: &'static str| {
        row()
            .key(key)
            .h(30.0)
            .px(10.0)
            .gap(6.0)
            .items_center()
            .radius(7.0)
            .bg(Color::rgb(0xFFFFFF).with_alpha(0.1))
            .hover_bg(Color::rgb(0xFFFFFF).with_alpha(0.2))
            .child(icon(name, 13.0).color(white))
            .child(text(label).ty(CAPTION).color(white).nowrap())
    };
    let mut actions = row().gap(6.0).items_center().shrink0();
    if let Some(bytes) = view.bytes.clone() {
        let (b2, b3) = (bytes.clone(), bytes);
        let (n2, file) = (view.name.clone(), view.path.clone());
        actions = actions
            .child(action("korat-viewer-copy", "Copy", "复制").on_click(move |app: &mut App| jobs::copy_image(app, b2.clone())))
            .child(action("korat-viewer-save", "Download", "另存为").on_click(move |app: &mut App| match &file {
                // (the file itself: what is held of it here may be only how it looks)
                Some(f) if !cfg!(target_family = "wasm") && f.exists() => jobs::save_copy(app, f.clone(), n2.clone()),
                _ => jobs::save_as(app, b3.clone(), n2.clone()),
            }));
    }
    if let Some(path) = view.path.clone() {
        actions = actions.child(action("korat-viewer-open", "ExternalLink", if cfg!(target_family = "wasm") { "打开原文件" } else { "用默认应用打开" }).on_click(move |_: &mut App| jobs::open_path(&path)));
    }
    let bottom = row().w_full().h(bottom_h).shrink0().px(20.0).pb(12.0).gap(16.0).items_center().child(words).child(actions);
    let page = col().w_full().h_full().child(top).child(stage).child(bottom).on_click(|_: &mut App| {});
    let overlay = div().key("korat-viewer").bg(Color::rgb(0x0B0B0B).with_alpha(0.94)).child(page).modal_layer(Some(Rc::new(close_viewer))).on_key_global(move |app: &mut App, press| match press.key {
        Key::Escape => {
            close_viewer(app);
            true
        }
        Key::Left => {
            step(app, -1);
            true
        }
        Key::Right => {
            step(app, 1);
            true
        }
        Key::Char(' ') if !video => look3d::play_or_stop(),
        _ => false,
    });
    Some(overlay)
}
