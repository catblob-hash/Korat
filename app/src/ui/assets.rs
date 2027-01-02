//! Media assets, as ComfyUI's: what Save wrote (the outputs folder, Generated) and what was put in (the inputs folder,
//! Imported), pictures, videos, audio, 3D models and other files, newest first: in a side panel, and in the loaders'
//! picker. All of it on this machine. Also what the files a node has look like.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use super::el::*;
use fluent::theme::*;
use fluent::{Rect, rect};
use serde_json::json;

use crate::app::{App, AssetsTab, ViewTarget};
use crate::brand::palette;
use crate::graph;
use crate::outputs::{self, Asset};
use crate::page::Page;
use crate::pics::{self, Pic};
#[cfg(not(target_family = "wasm"))]
use crate::decode;
use crate::{graph::Ty, look};

use super::pages;
use super::widgets::{E, tool};

/// The pixels kept of a thumbnail: the longer side of the largest tile (150) at 2x; of the picture of a file a node has.
const THUMB: u32 = 320;
const FACE: u32 = 1024;
/// Thumbnails read at once.
const LOADS: usize = 4;
/// How long a folder's list is trusted for changes made outside the app.
const STALE: Duration = Duration::from_secs(5);

/// What a file looks like, and what there is of it in a line (nothing for a picture's).
#[derive(Clone)]
pub enum Look {
    Loading,
    /// And whether it has a ground of its own.
    Ready(Pic, Arc<str>, bool),
    /// What is written in it.
    Page(Arc<Page>, Arc<str>),
    /// Nothing that can be drawn here: only what there is of it.
    None(Arc<str>),
}

#[derive(Default)]
struct Cache {
    lists: HashMap<(PathBuf, bool), (Instant, u64, Vec<Asset>)>,
    /// A file's thumbnail (or its larger picture, for a node), for the file as it was changed last; when it was last drawn.
    thumbs: HashMap<(PathBuf, u32), (SystemTime, Look, Instant)>,
    /// When a node's file was changed last and what it is, as last looked.
    files: HashMap<PathBuf, (Instant, Option<(SystemTime, Ty)>)>,
    loading: usize,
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

/// Thumbnails kept at most, and nodes' pictures; past it the ones drawn longest ago go (never one drawn in the last moments).
const KEPT: usize = 600;
const FACES: usize = 48;

/// What a node's file looks like, when that is known: none when it is no file, or one that is not looked at here.
pub fn look(app: &App, path: &Path) -> Look {
    look_at(app, path, FACE)
}

/// The same, as small as a thumbnail.
pub fn small_look(app: &App, path: &Path) -> Look {
    look_at(app, path, THUMB)
}

fn look_at(app: &App, path: &Path, side: u32) -> Look {
    let known = CACHE.with(|c| {
        let mut c = c.borrow_mut();
        if let Some((at, f)) = c.files.get(path)
            && at.elapsed() < STALE
        {
            return *f;
        }
        let f = std::fs::metadata(path).and_then(|m| m.modified()).ok().map(|m| (m, outputs::played(path).or_else(|| outputs::kind_of_file(path)).unwrap_or(Ty::File)));
        c.files.retain(|_, (at, _)| at.elapsed() < STALE * 10);
        c.files.insert(path.to_path_buf(), (Instant::now(), f));
        f
    });
    known.map_or_else(|| Look::None("".into()), |(modified, ty)| thumb(app, path, Some(ty), modified, side))
}

/// A file's picture (`ty`: what it is, where it is none itself) when it is ready; asked for (a few at a time) when not.
/// Asked by a tile's painter, so only tiles in view read their files.
fn thumb(app: &App, path: &Path, ty: Option<Ty>, modified: SystemTime, side: u32) -> Look {
    CACHE.with(|c| {
        let mut c = c.borrow_mut();
        let now = Instant::now();
        let key = (path.to_path_buf(), side);
        match c.thumbs.get_mut(&key) {
            Some((m, t, used)) if *m == modified => {
                *used = now;
                return t.clone();
            }
            _ => {}
        }
        if c.loading >= LOADS {
            return Look::Loading;
        }
        let most = if side == FACE { FACES } else { KEPT };
        if c.thumbs.keys().filter(|k| k.1 == side).count() >= most {
            let mut old: Vec<(Instant, (PathBuf, u32))> =
                c.thumbs.iter().filter(|(k, (_, t, used))| k.1 == side && !matches!(t, Look::Loading) && now.duration_since(*used) > Duration::from_secs(2)).map(|(p, (_, _, used))| (*used, p.clone())).collect();
            old.sort();
            for (_, p) in old.into_iter().take(most / 4) {
                if let Some((_, Look::Ready(pic, ..), _)) = c.thumbs.remove(&p) {
                    pic.release();
                }
            }
        }
        if let Some((_, Look::Ready(old, ..), _)) = c.thumbs.remove(&key) {
            old.release();
        }
        c.loading += 1;
        c.thumbs.insert(key.clone(), (modified, Look::Loading, now));
        app.spawn(move |task| {
            let made = match ty {
                Some(ty) => {
                    let s = look::small(ty, &key.0, side);
                    match (s.img, s.page) {
                        (Some(img), _) => Look::Ready(pics::of_rgba(img, side, None), s.facts.into(), s.sheet),
                        (None, Some(p)) => Look::Page(p, s.facts.into()),
                        (None, None) => Look::None(s.facts.into()),
                    }
                }
                None => small(&key.0, side).map_or_else(|| Look::None("".into()), |img| Look::Ready(pics::of_rgba(img, side, None), "".into(), true)),
            };
            task.post(move |_| {
                CACHE.with(|c| {
                    let mut c = c.borrow_mut();
                    c.loading = c.loading.saturating_sub(1);
                    match c.thumbs.get_mut(&key) {
                        Some((m, t, _)) if *m == modified => *t = made,
                        _ => {
                            if let Look::Ready(pic, ..) = made {
                                pic.release();
                            }
                        }
                    }
                });
                repaint();
            });
        });
        Look::Loading
    })
}

/// A picture, `side` at most or as it is. (In a browser: made small where the file is.)
fn small(path: &Path, side: u32) -> Option<image::RgbaImage> {
    #[cfg(target_family = "wasm")]
    return crate::web::glance(path, side).map(|g| g.0);
    #[cfg(not(target_family = "wasm"))]
    {
        let _ = side;
        decode::load(path).ok()
    }
}

/// All there is in a folder but, among what was made, the words Save writes beside the rest.
fn media_of(app: &App, output: bool) -> Vec<Asset> {
    let mut v = of_kind(app, "", !output, output);
    v.retain(|a| !output || a.kind != Some(Ty::File) || !matches!(a.path.extension().and_then(|e| e.to_str()), Some("txt" | "json" | "md" | "csv" | "tsv")));
    v
}

/// The mark on a video's first picture.
pub fn played(ui: &mut fluent::Ui<'_>, x: f32, y: f32, z: f32) {
    ui.fill(rect(x - 15.0 * z, y - 15.0 * z, 30.0 * z, 30.0 * z), 15.0 * z, fluent::Color::rgb(0x000000).with_alpha(0.45));
    ui.named_icon("Play", x + 1.0 * z, y, 14.0 * z, fluent::Color::rgb(0xFFFFFF), 0.0);
}

fn fitted(pic: Pic, cell: Rect) -> Rect {
    let s = (cell.w / pic.w as f32).min(cell.h / pic.h as f32);
    let (w, h) = (pic.w as f32 * s, pic.h as f32 * s);
    rect(cell.x + (cell.w - w) * 0.5, cell.y + (cell.h - h) * 0.5, w, h)
}

/// An asset as a square with its name under it.
fn tile(app: &App, a: &Asset, size: f32, chosen: bool) -> E {
    let t = theme();
    let _ = app;
    let ty = a.kind.or(a.video.then_some(Ty::Video)).or(a.audio.then_some(Ty::Audio));
    let video = a.video;
    let (path, modified) = (a.path.clone(), a.modified);
    let mark = match a.kind {
        Some(t) => graph::n_api::ty_icon(t),
        None if a.video => "MonitorPlay",
        None if a.audio => "Volume2",
        None => "Image",
    };
    let (ground, ink, words) = (t.control_fill, t.text_tertiary, t.text_secondary);
    let id = hash_key(("korat-asset-face", a.value.as_str()));
    let face = custom::<App>(move |app, ui, r| {
        ui.block(r, 6.0, ground);
        let read = thumb(app, &path, ty, modified, THUMB);
        let solid = ui.glide(id, !matches!(read, Look::Loading) as u8 as f32, motion::NORMAL);
        match read {
            Look::Loading => {}
            // (what stands free on the tile has no edge of its own)
            Look::Ready(p, _, sheet) => {
                pics::draw(ui, p, fitted(p, r), if sheet { 6.0 } else { 0.0 }, solid, pics::Spot::Node);
                if video {
                    played(ui, r.x + r.w * 0.5, r.y + r.h * 0.5, 1.0);
                }
            }
            Look::Page(p, _) => pages::paint(ui, &p, r, 0.62, words, ink),
            Look::None(_) => ui.named_icon(mark, r.x + r.w * 0.5, r.y + r.h * 0.5, 20.0, ink, 0.0),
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
        .when(chosen, |e| e.bg(t.accent.fade(0.2)).border(t.accent))
        .role(Role::Button)
        .aria_label(a.name.clone())
        .tip(a.name.clone())
        .child(face)
        .child(raw_text(file).ty(FINE).color(t.text_secondary).ellipsis().w(size))
}

/// A row of choices, one lit.
fn chips(key: &'static str, names: &[&'static str], on: usize, pick: impl Fn(usize) + Clone + 'static) -> E {
    let t = theme();
    let mut r = row().key(key).gap(2.0).p(2.0).radius(CORNER).bg(palette().well2).shrink0();
    for (i, name) in names.iter().enumerate() {
        let pick = pick.clone();
        r = r.child(
            div()
                .key((key, i))
                .px(10.0)
                .h(24.0)
                .center()
                .radius(5.0)
                .slides_in((key, "chosen"))
                .when(i == on, |e| e.bg(palette().pick))
                .when(i != on, |e| e.hover_bg(t.subtle_hover))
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
        .child(row().flex1().min_w(0.0).h(30.0).px(8.0).gap(6.0).items_center().radius(7.0).bg(t.control_fill).field_box(false).child(icon("Search", 12.0).color(t.text_tertiary)).child(div().flex1().min_w(0.0).child(search)))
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
    // (as high whatever is found)
    let body = div().w_full().h(408.0);
    let body = if found.is_empty() { body.center().child(text("（无）").ty(CAPTION).color(t.text_tertiary)) } else { body.scroll_y().child(grid) };
    flyout_panel::<App>().key("korat-graph-combo").w(436.0).p(8.0).gap(8.0).child(head).child(body).popover_at(x, y, close)
}

// ---------------------------------------------------------------- the side panel

/// Shows a picture file, and a file looked at as one, in the viewer (others open in their program).
/// The way into the folder of what is listed. A browser opens no folder of another machine: into the inputs folder, files are uploaded.
fn folder_tool(dir: PathBuf, inputs: bool, side: f32, glyph: f32) -> Option<E> {
    if cfg!(target_family = "wasm") {
        return inputs.then(|| tool("korat-assets-upload", "Upload", "上传", side, glyph).on_click(bring_in));
    }
    Some(tool("korat-assets-folder", "FolderOpen", "打开文件夹", side, glyph).on_click(move |_: &mut App| crate::jobs::open_path(&dir)))
}

/// Files picked, into the inputs folder.
fn bring_in(app: &mut App) {
    let dir = app.inputs_dir();
    app.spawn(move |task| {
        let wrong: Vec<String> = crate::pick::FileDialog::new().pick_files().unwrap_or_default().iter().filter_map(|p| graph::import_file(&dir, p).err()).collect();
        task.post(move |_| {
            wrong.into_iter().for_each(toast_error);
            repaint();
        });
    });
}

fn open_asset(app: &mut App, a: &Asset) {
    if let Some(ty) = a.kind.filter(|t| look::seen(*t, &a.path)) {
        app.viewer = Some(ViewTarget::File(ty, a.path.clone()));
        repaint();
        return;
    }
    if a.audio {
        app.viewer = Some(ViewTarget::File(Ty::Audio, a.path.clone()));
        repaint();
        return;
    }
    if a.video || a.kind.is_some() {
        crate::jobs::open_path(&a.path);
        return;
    }
    super::gallery::open_files(app, vec![a.path.clone()]);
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
    // (read once: the menu is drawn again while the pointer moves over it)
    let made = use_state("korat-asset-origin", || (std::path::PathBuf::new(), false));
    if made.get().0 != a.path {
        made.set((a.path.clone(), crate::origin::read(&a.path).is_some()));
    }
    let (open, shown, copied, gone) = (a.clone(), a.path.clone(), a.path.clone(), a.path.clone());
    let mut rows = vec![
        menu_row("打开", move |app: &mut App| open_asset(app, &open)).icon("Maximize2"),
        menu_row(crate::jobs::REVEAL.0, move |_: &mut App| crate::jobs::reveal_path(&shown)).icon(crate::jobs::REVEAL.1),
    ];
    if made.get().1 && app.open.is_some() {
        let path = a.path.clone();
        rows.push(
            menu_row("打开工作流", move |app: &mut App| {
                if crate::library::import(app, &path) {
                    app.home = false;
                }
            })
            .icon("Workflow"),
        );
    }
    if !a.video && !a.audio && a.kind.is_none() {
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
    Some(menu_panel(rows, close).key("korat-asset-menu").popover_at(x, y, move |a| dismiss(a)))
}

/// The home screen's page of them: Generated and Imported, searched by name.
/// The assets' page: what every instance uses. Pictures and clips (made here or put in), the saved workflows, the
/// models of the instance that is open.
pub fn page(app: &mut App) -> super::home::Page {
    let on = app.assets_tab;
    let tabs = [(AssetsTab::Media, "媒体"), (AssetsTab::Workflows, "工作流"), (AssetsTab::Models, "模型")]
        .into_iter()
        .map(|(tab, name)| {
            super::home::tab(name, tab == on).key(("korat-assets-tab", tab)).on_click(move |app: &mut App| {
                app.assets_tab = tab;
                repaint();
            })
        })
        .collect();
    let (tools, body) = match on {
        AssetsTab::Media => media(app),
        AssetsTab::Workflows => super::home::workflows(app),
        AssetsTab::Models => super::side::models_page(app),
    };
    super::home::Page { tabs, tools, body }
}

/// Pictures and clips, made here (Save's folder) or put in, found by name: its tools, what it lists.
fn media(app: &App) -> (Vec<E>, E) {
    let t = theme();
    let from = use_state("korat-assets-from", || 0usize);
    let on = from.get();
    let dir = if on == 0 { app.outputs_dir() } else { app.inputs_dir() };
    let (q_box, q) = super::home::search("korat-assets-q", 220.0);
    let mut found = media_of(app, on == 0);
    found.retain(|a| q.is_empty() || a.name.to_lowercase().contains(&q));
    let mut tools = vec![chips("korat-assets-from", &["生成", "导入"], on, move |i| from.set(i)), q_box];
    tools.extend(folder_tool(dir, on == 1, 28.0, 15.0));
    let mut body = if found.is_empty() { div().w_full().py(120.0).center().child(text("（无）").ty(BODY).color(t.text_tertiary)) } else { tiles(app, &found, 150.0).gap(6.0).ml(-4.0) };
    if let Some(m) = asset_menu(app) {
        body = body.child(m);
    }
    (tools, super::home::scroll("korat-page-assets", 1600.0, body))
}

/// Assets side by side: a click opens one, a right click has its menu.
fn tiles(app: &App, found: &[Asset], size: f32) -> E {
    let mut grid = row().w_full().wrap();
    for a in found {
        let (open, menu) = (a.clone(), a.clone());
        grid = grid.child(tile(app, a, size, false).on_click(move |app: &mut App| open_asset(app, &open)).on_context_menu(move |_: &mut App, ev| {
            use_state("korat-asset-menu", || -> AssetMenu { None }).set(Some((menu.clone(), ev.x, ev.y)));
            repaint();
        }));
    }
    grid
}

/// The side panel: Generated (the outputs folder) and Imported (the inputs folder), newest first.
pub fn panel(app: &App) -> E {
    let t = theme();
    let from = use_state("korat-assets-from", || 0usize);
    let on = from.get();
    let found = media_of(app, on == 0);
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
        .children(folder_tool(dir, on == 1, 26.0, 13.0))
        .child(tool("korat-assets-close", "X", "关闭", 26.0, 12.0).on_click(super::side::close));
    let grid = tiles(app, &found, 84.0).gap(2.0).p(6.0);
    let body = if found.is_empty() { div().w_full().py(32.0).center().child(text("（无）").ty(CAPTION).color(t.text_tertiary)) } else { div().w_full().flex1().min_h(0.0).scroll_y().child(grid) };
    let mut p = col().key("korat-assets").w_full().h_full().child(head).child(body);
    if let Some(m) = asset_menu(app) {
        p = p.child(m);
    }
    p
}
