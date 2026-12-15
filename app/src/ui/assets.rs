//! Media assets, as ComfyUI's: what Save wrote (the outputs folder, Generated) and what was put in (the inputs folder,
//! Imported), pictures, videos and audio, newest first: in a side panel, and in the loaders' picker. All of it on this
//! machine.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use super::el::*;
use fluent::theme::*;
use fluent::{Rect, rect};
use serde_json::json;

use crate::app::{App, ViewTarget};
use crate::graph;
use crate::outputs::{self, Asset};
use crate::pics::{self, Pic};

use super::widgets::{E, tool};

/// A thumbnail's longer side.
const THUMB: u32 = 256;
/// Thumbnails read at once.
const LOADS: usize = 4;
/// How long a folder's list is trusted for changes made outside the app.
const STALE: Duration = Duration::from_secs(5);

enum Thumb {
    Loading,
    Ready(Pic),
    Failed,
}

#[derive(Default)]
struct Cache {
    lists: HashMap<(PathBuf, bool), (Instant, u64, Vec<Asset>)>,
    thumbs: HashMap<PathBuf, (SystemTime, Thumb)>,
    loading: usize,
    /// The job the viewer shows an asset by (released when another is shown).
    viewing: Option<u64>,
}

thread_local! {
    static CACHE: RefCell<Cache> = RefCell::new(Cache::default());
}

/// A folder's assets: read again when the app wrote or removed one, or every few seconds.
pub fn list(dir: &Path, output: bool) -> Vec<Asset> {
    let now = outputs::generation();
    CACHE.with(|c| {
        let mut c = c.borrow_mut();
        let key = (dir.to_path_buf(), output);
        if let Some((at, g, v)) = c.lists.get(&key)
            && *g == now
            && at.elapsed() < STALE
        {
            return v.clone();
        }
        let v = outputs::assets(dir, output);
        c.lists.insert(key, (Instant::now(), now, v.clone()));
        v
    })
}

/// The inputs folder's of a kind ("image", "video", "audio"; "" all) and the outputs folder's, newest first.
fn of_kind(app: &App, kind: &str, inputs: bool, outputs: bool) -> Vec<Asset> {
    let mut v = Vec::new();
    if inputs {
        // (the inputs folder is flat: what is in a folder of it is not a loader's)
        v.extend(list(&app.inputs_dir(), false).into_iter().filter(|a| !a.name.contains('/')));
    }
    if outputs {
        v.extend(list(&app.outputs_dir(), true));
    }
    v.retain(|a| kind.is_empty() || graph::asset_kind(a) == kind);
    v.sort_by(|a, b| b.modified.cmp(&a.modified).then(a.name.cmp(&b.name)));
    v
}

/// A picture file's thumbnail when it is ready; asked for (a few at a time) when not.
fn thumb(app: &App, path: &Path, modified: SystemTime) -> Option<Pic> {
    CACHE.with(|c| {
        let mut c = c.borrow_mut();
        match c.thumbs.get(path) {
            Some((m, Thumb::Ready(p))) if *m == modified => return Some(*p),
            Some((m, _)) if *m == modified => return None,
            _ => {}
        }
        if c.loading >= LOADS {
            return None;
        }
        if c.thumbs.len() > 800 {
            for (_, (_, t)) in c.thumbs.drain() {
                if let Thumb::Ready(p) = t {
                    p.release();
                }
            }
        }
        if let Some((_, Thumb::Ready(old))) = c.thumbs.remove(path) {
            old.release();
        }
        c.loading += 1;
        c.thumbs.insert(path.to_path_buf(), (modified, Thumb::Loading));
        let p = path.to_path_buf();
        app.spawn(move |task| {
            let made = std::fs::read(&p).ok().and_then(|b| pics::texture(&b, THUMB).ok()).map(|(pic, _)| pic);
            task.post(move |_| {
                CACHE.with(|c| {
                    let mut c = c.borrow_mut();
                    c.loading = c.loading.saturating_sub(1);
                    match c.thumbs.get_mut(&p) {
                        Some((m, t)) if *m == modified => *t = made.map_or(Thumb::Failed, Thumb::Ready),
                        _ => {
                            if let Some(pic) = made {
                                pic.release();
                            }
                        }
                    }
                });
                repaint();
            });
        });
        None
    })
}

fn fitted(pic: Pic, cell: Rect) -> Rect {
    let s = (cell.w / pic.w as f32).min(cell.h / pic.h as f32);
    let (w, h) = (pic.w as f32 * s, pic.h as f32 * s);
    rect(cell.x + (cell.w - w) * 0.5, cell.y + (cell.h - h) * 0.5, w, h)
}

/// An asset as a square with its name under it.
fn tile(app: &App, a: &Asset, size: f32, chosen: bool) -> E {
    let t = theme();
    let pic = if a.video || a.audio { None } else { thumb(app, &a.path, a.modified) };
    let mark = if a.video {
        "MonitorPlay"
    } else if a.audio {
        "Volume2"
    } else {
        "Image"
    };
    let (ground, ink) = (t.control_fill, t.text_tertiary);
    let face = custom::<App>(move |_, ui, r| {
        ui.fill(r, 6.0, ground);
        match pic {
            Some(p) => ui.image(p.id, fitted(p, rect(r.x + 2.0, r.y + 2.0, r.w - 4.0, r.h - 4.0)), 4.0, 1.0),
            None => ui.named_icon(mark, r.x + r.w * 0.5, r.y + r.h * 0.5, 20.0, ink, 0.0),
        }
    })
    .size(size, size)
    .pass_through();
    let file = a.name.rsplit('/').next().unwrap_or(&a.name).to_owned();
    col()
        .key(("korat-asset", a.value.clone()))
        .w(size + 8.0)
        .p(4.0)
        .gap(3.0)
        .radius(8.0)
        .hover_bg(t.subtle_hover)
        .when(chosen, |e| e.bg(t.accent.fade(0.16)).border(t.accent))
        .role(Role::Button)
        .aria_label(a.name.clone())
        .tip(a.name.clone())
        .child(face)
        .child(raw_text(file).ty(FINE).color(t.text_secondary).ellipsis().w(size))
}

/// A row of choices, one lit.
fn chips(key: &'static str, names: &[&'static str], on: usize, pick: impl Fn(usize) + Clone + 'static) -> E {
    let t = theme();
    let mut r = row().key(key).gap(2.0).p(2.0).radius(7.0).bg(t.control_fill).shrink0();
    for (i, name) in names.iter().enumerate() {
        let pick = pick.clone();
        r = r.child(
            div()
                .key((key, i))
                .px(10.0)
                .h(24.0)
                .center()
                .radius(5.0)
                .when(i == on, |e| e.bg(t.layer).border(t.card_stroke))
                .hover_bg(t.subtle_hover)
                .role(Role::Tab)
                .aria_selected(i == on)
                .child(text(*name).ty(CAPTION).color(if i == on { t.text_primary } else { t.text_secondary }).nowrap())
                .on_click(move |_: &mut App| {
                    pick(i);
                    repaint();
                }),
        );
    }
    r
}

// ---------------------------------------------------------------- the loaders' picker

/// Load Image / Video / Audio's file, ComfyUI's way: the inputs and outputs folders' of its kind as thumbnails, newest
/// first, searched by name; or one uploaded.
pub fn picker(app: &App, id: u64, key: &'static str, kind: &'static str, (x, y): (f32, f32)) -> E {
    let t = theme();
    let query = use_state("korat-pick-q", String::new);
    let from = use_state("korat-pick-from", || 0usize);
    // (the search takes the keys when the picker opens)
    let opened = use_state("korat-pick-opened", || (0u64, 0i64, 0i64));
    let this = (id, x as i64, y as i64);
    if opened.get() != this {
        opened.set(this);
        query.set(String::new());
        focus_request(("field", "korat-pick-search"));
    }
    let q = query.get().trim().to_lowercase();
    let on = from.get();
    let cur = app.graph.node(id).map(|n| n.text(key)).unwrap_or_default();
    let mut found = of_kind(app, kind, on != 2, on != 1);
    if !q.is_empty() {
        found.retain(|a| a.name.to_lowercase().contains(&q));
    }
    let close = |app: &mut App| {
        app.graph.combo = None;
        repaint();
    };
    let set_q = query.clone();
    let search = field::<App>("korat-pick-search", query.get())
        .ph("搜索")
        .ty(BODY_SMALL)
        .bare()
        .on_change(move |_, v| {
            set_q.set(v);
            repaint();
        })
        .on_key(move |app: &mut App, k: &fluent::KeyPress| {
            if k.key == fluent::Key::Escape {
                close(app);
                return true;
            }
            false
        })
        .build();
    let pick_from = from.clone();
    let head = row()
        .w_full()
        .gap(6.0)
        .items_center()
        .child(row().flex1().min_w(0.0).h(30.0).px(8.0).gap(6.0).items_center().radius(7.0).bg(t.control_fill).border(t.control_stroke).child(icon("Search", 12.0).color(t.text_tertiary)).child(div().flex1().min_w(0.0).child(search)))
        .child(chips("korat-pick-from", &["全部", "导入", "生成"], on, move |i| pick_from.set(i)))
        .child(tool("korat-pick-upload", "Upload", "上传", 30.0, 13.0).on_click(move |app: &mut App| {
            close(app);
            graph::upload(app, id);
        }));
    let mut grid = row().w_full().wrap().gap(4.0);
    for a in &found {
        let value = a.value.clone();
        grid = grid.child(tile(app, a, 92.0, a.value == cur).on_click(move |app: &mut App| {
            graph::set_param(app, id, key, json!(value));
            graph::save(app);
            close(app);
        }));
    }
    let body = if found.is_empty() { div().w_full().py(24.0).center().child(text("（无）").ty(CAPTION).color(t.text_tertiary)) } else { div().w_full().max_h(408.0).scroll_y().child(grid) };
    flyout_panel::<App>().key("korat-graph-combo").w(436.0).p(8.0).gap(8.0).child(head).child(body).popover_at(x, y, close)
}

// ---------------------------------------------------------------- the side panel

/// Shows a picture file in the viewer (others open in their program).
fn open_asset(app: &mut App, a: &Asset) {
    if a.video || a.audio {
        crate::jobs::open_path(&a.path);
        return;
    }
    let path = a.path.clone();
    app.spawn(move |task| {
        let Ok(bytes) = std::fs::read(&path) else { return };
        let Ok((pic, natural)) = pics::texture(&bytes, pics::FULL) else { return };
        task.post(move |app| {
            let job = app.next_key();
            app.jobs.insert(job, crate::app::Job { state: "done".into(), image: Some(pic), natural: Some(natural), bytes: Some(Arc::new(bytes)), file: Some(path), ..crate::app::Job::default() });
            if let Some(old) = CACHE.with(|c| c.borrow_mut().viewing.replace(job))
                && app.viewer != Some(ViewTarget::Job(old))
                && let Some(j) = app.jobs.remove(&old)
                && let Some(p) = j.image
            {
                p.release();
            }
            app.viewer = Some(ViewTarget::Job(job));
            repaint();
        });
    });
}

/// The asset a right click is on, and where.
type AssetMenu = Option<(Asset, f32, f32)>;

fn asset_menu(app: &App) -> Option<E> {
    let state = use_state("korat-asset-menu", || -> AssetMenu { None });
    let (a, x, y) = state.get()?;
    let close: fluent::el::Handler<App> = {
        let state = state.clone();
        std::rc::Rc::new(move |_: &mut App| {
            state.set(None);
            repaint();
        })
    };
    let (open, shown, copied, gone) = (a.clone(), a.path.clone(), a.path.clone(), a.path.clone());
    let mut rows = vec![
        menu_row("打开", move |app: &mut App| open_asset(app, &open)).icon("Maximize2"),
        menu_row(if cfg!(target_os = "macos") { "在访达中显示" } else { "在文件夹中显示" }, move |_: &mut App| crate::jobs::reveal_path(&shown)).icon("FolderOpen"),
    ];
    if !a.video && !a.audio {
        rows.push(
            menu_row("复制图片", move |app: &mut App| {
                if let Ok(b) = std::fs::read(&copied) {
                    crate::jobs::copy_image(app, Arc::new(b));
                }
            })
            .icon("Copy"),
        );
    }
    rows.push(
        menu_row("移到废纸篓", move |app: &mut App| {
            if let Err(e) = outputs::to_trash(&gone) {
                app.graph.note = Some(e);
            }
            outputs::touch();
        })
        .icon("Trash2")
        .danger()
        .separated(),
    );
    let dismiss = close.clone();
    let _ = app;
    Some(menu_panel(rows, close).key("korat-asset-menu").popover_at(x, y, move |a| dismiss(a)))
}

/// The side panel: Generated (the outputs folder) and Imported (the inputs folder), newest first.
pub fn panel(app: &App) -> E {
    let t = theme();
    let from = use_state("korat-assets-from", || 0usize);
    let on = from.get();
    let found = if on == 0 { of_kind(app, "", false, true) } else { of_kind(app, "", true, false) };
    let pick = from.clone();
    let dir = if on == 0 { app.outputs_dir() } else { app.inputs_dir() };
    let head = row()
        .w_full()
        .h(40.0)
        .px(10.0)
        .gap(4.0)
        .items_center()
        .shrink0()
        .border_bottom(t.divider)
        .child(chips("korat-assets-from", &["生成", "导入"], on, move |i| pick.set(i)))
        .child(div().flex1())
        .child(tool("korat-assets-folder", "FolderOpen", "打开文件夹", 26.0, 13.0).on_click(move |_: &mut App| crate::jobs::open_path(&dir)))
        .child(tool("korat-assets-close", "X", "关闭", 26.0, 12.0).on_click(super::side::close));
    let mut grid = row().w_full().wrap().gap(2.0).p(6.0);
    for a in &found {
        let (open, menu) = (a.clone(), a.clone());
        grid = grid.child(tile(app, a, 84.0, false).on_click(move |app: &mut App| open_asset(app, &open)).on_context_menu(move |_: &mut App, ev| {
            use_state("korat-asset-menu", || -> AssetMenu { None }).set(Some((menu.clone(), ev.x, ev.y)));
            repaint();
        }));
    }
    let body = if found.is_empty() { div().w_full().py(32.0).center().child(text("（无）").ty(CAPTION).color(t.text_tertiary)) } else { div().w_full().flex1().min_h(0.0).scroll_y().child(grid) };
    let mut p = col().key("korat-assets").w_full().h_full().child(head).child(body);
    if let Some(m) = asset_menu(app) {
        p = p.child(m);
    }
    p
}
