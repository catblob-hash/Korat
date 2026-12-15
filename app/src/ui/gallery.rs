//! The viewer: one picture over the window, at the window's size or its own; ← → go through the pictures the tab's
//! nodes show.

use std::rc::Rc;
use std::sync::Arc;

use super::el::*;
use fluent::theme::*;
use fluent::ui::Key;

use crate::app::{App, ViewTarget};
use crate::jobs;
use crate::pics::Pic;

use super::widgets::{E, fit, photo_tool};

/// Every picture the tab's nodes show, in the order of the nodes.
fn siblings(app: &App) -> Vec<ViewTarget> {
    app.graph.nodes.iter().flat_map(|n| n.shown.iter()).filter(|id| app.jobs.get(*id).is_some_and(|j| j.image.is_some())).map(|id| ViewTarget::Job(*id)).collect()
}

struct Shown {
    pic: Pic,
    natural: (f32, f32),
    bytes: Option<Arc<Vec<u8>>>,
    params: serde_json::Value,
    name: String,
    path: Option<std::path::PathBuf>,
}

fn shown(app: &App, target: &ViewTarget) -> Option<Shown> {
    let ViewTarget::Job(id) = target;
    let job = app.jobs.get(id)?;
    let pic = job.image?;
    let name = job.file.as_ref().and_then(|f| f.file_name()).map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "korat.png".into());
    let natural = job.natural.map(|(w, h)| (w as f32, h as f32)).unwrap_or((pic.w as f32, pic.h as f32));
    Some(Shown { pic, natural, bytes: job.bytes.clone(), params: job.params.clone(), name, path: job.file.clone() })
}

fn step(app: &mut App, by: isize) {
    let Some(target) = app.viewer.clone() else {
        return;
    };
    let list = siblings(app);
    let Some(at) = list.iter().position(|t| *t == target) else {
        return;
    };
    let next = at as isize + by;
    if next < 0 || next as usize >= list.len() {
        return;
    }
    app.viewer = Some(list[next as usize].clone());
    repaint();
}

fn close_viewer(app: &mut App) {
    app.viewer = None;
    repaint();
}

/// What a generation's parameters say, in a line.
fn facts(params: &serde_json::Value) -> Vec<String> {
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
    if !get("steps").is_empty() {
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

pub fn viewer(app: &mut App) -> Option<E> {
    let target = app.viewer.clone()?;
    let Some(view) = shown(app, &target) else {
        app.viewer = None;
        return None;
    };
    let list = siblings(app);
    let at = list.iter().position(|t| *t == target).unwrap_or(0);
    let zoomed = use_state("korat-viewer-zoom", || false);
    let zoom = zoomed.get();
    let white = Color::rgb(0xFFFFFF);
    let dim = Color::argb(0xB3FFFFFF);
    let (win_w, win_h) = window_size();
    let top_h = 44.0;
    let bottom_h = 84.0;
    let room = (win_w - 120.0, win_h - top_h - bottom_h - 16.0);
    let (w, h) = if zoom { (view.natural.0.min(room.0.max(1.0) * 4.0), view.natural.1.min(room.1.max(1.0) * 4.0)) } else { fit(view.natural, room.0.max(64.0), room.1.max(64.0)) };
    let flip = zoomed.clone();
    let top = row()
        .w_full()
        .h(top_h)
        .shrink0()
        .pl(super::lights_w() + 8.0)
        .pr(12.0)
        .gap(10.0)
        .items_center()
        .child(text(format!("{} / {}", at + 1, list.len().max(1))).ty(CAPTION_STRONG).color(dim).nowrap())
        .child(raw_text(view.name.clone()).ty(MONO_SMALL).color(dim).ellipsis().flex1().min_w(0.0))
        .child(photo_tool("korat-viewer-zoom", if zoom { "Shrink" } else { "ZoomIn" }, if zoom { "适应窗口" } else { "原始大小" }).on_click(move |_| {
            flip.update(|z| *z = !*z);
            repaint();
        }))
        .child(photo_tool("korat-viewer-close", "X", "关闭（Esc）").on_click(close_viewer));
    let picture: E = image(view.pic.id, (view.pic.w, view.pic.h)).size(w, h).image_radius(4.0);
    let mut stage = row().key("korat-viewer-stage").flex1().min_h(0.0).w_full().center().clip();
    stage = if zoom { stage.child(col().key("korat-viewer-scroll").w_full().h_full().scroll_y().child(row().w_full().justify_center().py(8.0).child(picture))) } else { stage.child(picture) };
    if at > 0 {
        stage = stage.child(row().absolute().left(16.0).top(0.0).bottom(0.0).items_center().child(photo_tool("korat-viewer-prev", "ChevronLeft", "上一张（←）").on_click(|app: &mut App| step(app, -1))));
    }
    if at + 1 < list.len() {
        stage = stage.child(row().absolute().right(16.0).top(0.0).bottom(0.0).items_center().child(photo_tool("korat-viewer-next", "ChevronRight", "下一张（→）").on_click(|app: &mut App| step(app, 1))));
    }
    let prompt = view.params["prompt"].as_str().unwrap_or("").to_owned();
    let mut words = col().flex1().min_w(0.0).gap(4.0);
    if !prompt.is_empty() {
        words = words.child(raw_text(prompt).ty(BODY_SMALL).color(white).selectable().max_h(40.0).clip());
    }
    words = words.child(text(facts(&view.params).join(" · ")).ty(FINE).color(dim).selectable());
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
        let n2 = view.name.clone();
        actions = actions
            .child(action("korat-viewer-copy", "Copy", "复制").on_click(move |app: &mut App| jobs::copy_image(app, b2.clone())))
            .child(action("korat-viewer-save", "Download", "另存为").on_click(move |app: &mut App| jobs::save_as(app, b3.clone(), n2.clone())));
    }
    if let Some(path) = view.path.clone() {
        actions = actions.child(action("korat-viewer-open", "ExternalLink", "用系统打开").on_click(move |_: &mut App| jobs::open_path(&path)));
    }
    let bottom = row().w_full().h(bottom_h).shrink0().px(20.0).pb(12.0).gap(16.0).items_center().child(words).child(actions);
    let page = col().w_full().h_full().child(top).child(stage).child(bottom).on_click(|_: &mut App| {});
    let overlay = div().key("korat-viewer").bg(Color::rgb(0x0B0B0B).with_alpha(0.94)).child(page).modal_layer(Some(Rc::new(close_viewer))).on_key_global(|app: &mut App, press| match press.key {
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
        _ => false,
    });
    Some(overlay)
}
