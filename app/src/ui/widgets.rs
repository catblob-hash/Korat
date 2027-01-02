//! Small pieces the views share.

use std::cell::RefCell;
use std::collections::HashMap;
use std::hash::Hash;
use std::rc::Rc;
use std::sync::Arc;

use super::el::*;
use fluent::theme::*;
use fluent::ui::CursorKind;

use crate::app::App;
use crate::brand::palette;

pub type E = El<App>;

/// An icon button: a square that lights under the pointer.
pub fn tool(key: impl Hash, name: impl Into<IconRef>, label: impl Into<Arc<str>>, size: f32, icon_size: f32) -> E {
    let t = theme();
    row().key(key).center().size(size, size).radius(6.0).hover_bg(t.subtle_hover).press_bg(t.subtle_pressed).shrink0().tip(label).role(Role::Button).child(icon(name, icon_size).color(t.text_secondary))
}

/// What closes an instance, which stops it on its machine: red, wherever it is.
pub fn power(key: impl Hash, label: impl Into<Arc<str>>, size: f32, icon_size: f32) -> E {
    let red = palette().red;
    row().key(key).center().size(size, size).radius(6.0).hover_bg(red.with_alpha(0.16)).press_bg(red.with_alpha(0.26)).shrink0().tip(label).role(Role::Button).child(icon("Power", icon_size).color(red))
}

/// The same with one of the app's own icons.
pub fn svg_tool(key: impl Hash, name: &'static str, label: impl Into<Arc<str>>, size: f32, icon_size: f32, active: bool) -> E {
    let t = theme();
    let color = if active { t.text_primary } else { t.text_secondary };
    row().key(key).center().size(size, size).radius(6.0).hover_bg(t.subtle_hover).press_bg(t.subtle_pressed).when(active, |e| e.bg(t.subtle_pressed)).shrink0().tip(label).role(Role::Button).aria_pressed(active).child(svg(name, icon_size, color))
}

/// One of a pair of steps (back and forward) that has nowhere to go: there, but dim.
pub fn button_dim(can: bool, e: E) -> E {
    if can { e } else { e.opacity(0.35) }
}

// ---------------------------------------------------------------- lines

// (the line between two parts of the window, the sidebar and the page, the bar and the canvas, a list beside what it
// opens, is the divider along the edge of one of them: straight, edge to edge, the parts on one ground)

/// A line between things of one part: faded out towards both ends.
pub fn fade_line() -> E {
    custom::<App>(|_, ui, r| ui.fade_across(r, theme().divider)).w_full().h(1.0).shrink0().pass_through()
}

/// A 1-high line across `r` (at its top), `c` in its middle and nothing at its ends.
pub fn fade_across(ui: &mut fluent::Ui<'_>, r: fluent::Rect, c: Color) {
    ui.fade_across(r, c);
}

/// A 1-wide line down `r` (at its left), as [`fade_across`].
pub fn fade_down(ui: &mut fluent::Ui<'_>, r: fluent::Rect, c: Color) {
    ui.fade_down(r, c);
}

/// An icon button over a picture: a dark pill, legible on anything.
pub fn photo_tool(key: impl Hash, name: impl Into<IconRef>, label: impl Into<Arc<str>>) -> E {
    let white = Color::rgb(0xFFFFFF);
    row().key(key).center().size(28.0, 28.0).radius(7.0).bg(Color::rgb(0x000000).with_alpha(0.55)).hover_bg(Color::rgb(0x000000).with_alpha(0.75)).shrink0().tip(label).role(Role::Button).child(icon(name, 15.0).color(white))
}

/// How many positions the spinner turns through in a second, which is once around.
const SPINNER_STEPS: u32 = 8;

/// Turning while there is something to wait for: a position at a time, each asking only for the last frame's tree to be
/// painted again with the next one (and each drawn once into the glyph atlas).
pub fn spinner(size: f32) -> E {
    let color = theme().text_secondary;
    custom::<App>(move |_, ui, r| {
        static TURNING: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        let each = 1000 / u128::from(SPINNER_STEPS);
        let ms = TURNING.get_or_init(std::time::Instant::now).elapsed().as_millis();
        let step = (ms / each) as u32 % SPINNER_STEPS;
        ui.named_icon("LoaderCircle", r.x + r.w * 0.5, r.y + r.h * 0.5, size, color, (step * 360 / SPINNER_STEPS) as f32);
        ui.repaint_after((each - ms % each) as f32 / 1000.0);
    })
    .size(size, size)
    .shrink0()
    .pass_through()
}

/// A labelled row of a settings pane.
pub fn prow(label: impl Into<Arc<str>>, tip: Option<String>, control: E) -> E {
    named_row(label, tip, 92.0, control)
}

/// The same, its names in a column `name_w` wide.
pub fn named_row(label: impl Into<Arc<str>>, tip: Option<String>, name_w: f32, control: E) -> E {
    let t = theme();
    let mut name: E = text(label).ty(CAPTION).color(t.text_secondary).ellipsis().w(name_w).shrink0();
    if let Some(tip) = tip.filter(|t| !t.is_empty()) {
        name = name.tip(tip);
    }
    row().w_full().min_h(32.0).items_center().gap(8.0).child(name).child(div().flex1().min_w(0.0).child(control))
}

pub fn note(words: impl Into<Arc<str>>) -> E {
    let t = theme();
    text(words).ty(FINE).color(t.text_tertiary).w_full().pt(2.0).pb(4.0)
}

/// The size `natural` takes inside `w` by `h` without overflowing either.
pub fn fit(natural: (f32, f32), w: f32, h: f32) -> (f32, f32) {
    let (nw, nh) = (natural.0.max(1.0), natural.1.max(1.0));
    let scale = (w / nw).min(h / nh);
    (nw * scale, nh * scale)
}

/// A checkerboard-ish ground for pictures with transparency and empty canvases.
pub fn canvas_ground() -> Color {
    palette().well2
}

/// A slider over `min..=max`; `on_change` hears every value while it is dragged.
pub fn slider(key: impl Hash, value: f32, min: f32, max: f32, on_change: impl Fn(&mut App, f32) + 'static) -> E {
    let t = theme();
    let p = palette();
    let frac = ((value - min) / (max - min).max(1e-6)).clamp(0.0, 1.0);
    let f = Rc::new(on_change);
    div()
        .key(key)
        .h(22.0)
        .flex1()
        .min_w(60.0)
        .cursor(CursorKind::Hand)
        .role(Role::Slider)
        .aria_value(value as f64, min as f64, max as f64)
        .on_pointer(move |app: &mut App, ev| {
            let x = ((ev.x - ev.rect.x) / ev.rect.w.max(1.0)).clamp(0.0, 1.0);
            f(app, min + x * (max - min));
            repaint();
        })
        .child(div().absolute().left(0.0).right(0.0).top(10.0).h(3.0).radius(2.0).bg(p.track))
        .child(div().absolute().left(0.0).top(10.0).h(3.0).w_pct(frac * 100.0).radius(2.0).bg(t.accent))
        .child(div().absolute().left_pct(frac).top(5.0).size(13.0, 13.0).ml(-6.5).radius(7.0).bg(t.accent).border(p.tile))
}

/// Options side by side on a well, one chosen (in a tile: an editor's panel).
pub fn segmented(key: &'static str, options: &[&'static str], selected: usize, on_change: impl Fn(&mut App, usize) + 'static) -> E {
    let t = theme();
    let f = Rc::new(on_change);
    let p = palette();
    let mut bar = row().key(key).h(30.0).p(2.0).gap(2.0).radius(CORNER).bg(p.well2).role(Role::RadioGroup);
    for (i, label) in options.iter().enumerate() {
        let on = i == selected;
        let f = f.clone();
        bar = bar.child(
            row()
                .key((key, i))
                .flex1()
                .h_full()
                .px(10.0)
                .center()
                .radius(5.0)
                .slides_in((key, "chosen"))
                .when(on, |e| e.bg(p.pick))
                .when(!on, |e| e.hover_bg(t.subtle_hover))
                .role(Role::RadioButton)
                .aria_checked(on)
                .child(text(*label).ty(CAPTION).color(if on { p.text } else { p.sub }).nowrap())
                .on_click(move |app: &mut App| f(app, i)),
        );
    }
    bar
}

/// Options side by side on the page's ground, one chosen: the chosen one is the only shape.
pub fn choice(key: &'static str, options: &[&'static str], selected: usize, on_change: impl Fn(&mut App, usize) + 'static) -> E {
    let f = Rc::new(on_change);
    let p = palette();
    let mut bar = row().key(key).gap(2.0).role(Role::RadioGroup);
    for (i, label) in options.iter().enumerate() {
        let on = i == selected;
        let f = f.clone();
        bar = bar.child(
            row()
                .key((key, i))
                .h(32.0)
                .px(14.0)
                .center()
                .radius(CORNER)
                .slides_in((key, "chosen"))
                .when(on, |e| e.bg(p.raise))
                .when(!on, |e| e.hover_bg(p.hover).press_bg(p.press))
                .role(Role::RadioButton)
                .aria_checked(on)
                .child(text(*label).ty(if on { BODY_SMALL_STRONG } else { BODY_SMALL }).color(if on { p.text } else { p.sub }).nowrap())
                .on_click(move |app: &mut App| f(app, i)),
        );
    }
    bar
}

// ---------------------------------------------------------------- dialogs

/// A dialog: one panel in the middle of the window, what is behind it dimmed. A press outside it runs `on_backdrop`.
pub fn sheet(width: f32, body: E, on_backdrop: Option<Handler<App>>) -> E {
    dialog(width, body, on_backdrop)
}

/// How high a dialog with a list to look through is, whatever is found and whenever it comes.
pub fn list_sheet_height() -> f32 {
    (fluent::el::window_size().1 - 96.0).clamp(240.0, 600.0)
}

/// Such a dialog: its `head` (and what is under that), its list under a line, which scrolls. Nothing stands in for a list that is not there
/// yet.
pub fn list_sheet(key: &'static str, head: E, list: Option<E>, on_backdrop: Option<Handler<App>>) -> E {
    let body = col().w_full().h(list_sheet_height()).child(head);
    let list = list.map(|list| col().key((key, "all")).w_full().flex1().min_h(0.0).arrives().child(sheet_line()).child(div().key(key).w_full().flex1().min_h(0.0).scroll_y().child(list)));
    sheet(520.0, body.child(list), on_backdrop)
}

/// A hairline across a dialog.
pub fn sheet_line() -> E {
    div().w_full().h(1.0).shrink0().border_top_faded(theme().divider)
}

/// A dialog's first row: what it is, what about, its tools (the last one closes it).
pub fn sheet_head(title: &'static str, about: String, tools: Vec<E>) -> E {
    fluent::el::sheet_head(crate::i18n::tr(title).to_string(), about, tools)
}

/// A dialog's search row (what is typed is in a state of `state`'s key), with what goes at its end. Escape runs `leave`.
pub fn sheet_search(state: &'static str, key: &'static str, leave: fn(&mut App), end: Option<E>) -> (E, String) {
    let p = palette();
    let q = use_state(state, String::new);
    let words = q.get();
    let set = q.clone();
    let f = field::<App>(key, words.clone())
        .ty(BODY_SMALL)
        .bare()
        .on_change(move |_, v| {
            set.set(v);
            repaint();
        })
        .on_key(move |app: &mut App, k: &fluent::KeyPress| {
            if k.key == fluent::Key::Escape {
                leave(app);
                return true;
            }
            false
        })
        .build();
    let find = row().flex1().min_w(0.0).h(32.0).px(10.0).gap(8.0).items_center().radius(CORNER).bg(p.card).field_box(false).child(icon("Search", 13.0).color(p.dim)).child(div().flex1().min_w(0.0).child(f));
    let mut r = row().w_full().h(44.0).pl(20.0).pr(if end.is_some() { 12.0 } else { 20.0 }).pb(8.0).gap(8.0).items_center().shrink0().child(find);
    if let Some(e) = end {
        r = r.child(e);
    }
    (r, words.trim().to_lowercase())
}

/// The name over a group of a dialog's list.
pub fn sheet_group(name: E) -> E {
    row().w_full().h(30.0).px(20.0).pb(5.0).items_end().shrink0().child(name.ty(CAPTION).color(palette().dim).nowrap())
}

/// A row of a dialog's list: flat, lit under the pointer.
pub fn sheet_row(key: impl Hash) -> E {
    let p = palette();
    row().key(key).w_full().h(36.0).px(20.0).gap(10.0).items_center().shrink0().hover_bg(p.hover).press_bg(p.press)
}

/// The place of a row's tick: there when it is chosen.
pub fn ticked(on: bool) -> E {
    row().size(16.0, 16.0).center().shrink0().child(icon("Check", 14.0).color(palette().text).shown(on))
}

// ---------------------------------------------------------------- icons

/// Lucide icons (ISC licence) the toolkit's set does not have, plus its own, by name.
fn svg_paths(name: &str) -> &'static str {
    match name {
        "Brush" => r#"<path d="m9.06 11.9 8.07-8.06a2.85 2.85 0 1 1 4.03 4.03l-8.06 8.08"/><path d="M7.07 14.94c-1.66 0-3 1.35-3 3.02 0 1.33-2.5 1.52-2 2.02 1.08 1.1 2.49 2.02 4 2.02 2.2 0 4-1.8 4-4.04a3.01 3.01 0 0 0-3-3.02z"/>"#,
        "Eraser" => r#"<path d="m7 21-4.3-4.3c-1-1-1-2.5 0-3.4l9.6-9.6c1-1 2.5-1 3.4 0l5.6 5.6c1 1 1 2.5 0 3.4L13 21"/><path d="M22 21H7"/><path d="m5 11 9 9"/>"#,
        "Film" => r#"<rect width="18" height="18" x="3" y="3" rx="2"/><path d="M7 3v18"/><path d="M3 7.5h4"/><path d="M3 12h18"/><path d="M3 16.5h4"/><path d="M17 3v18"/><path d="M17 7.5h4"/><path d="M17 16.5h4"/>"#,
        "Layout" => r#"<rect width="18" height="7" x="3" y="3" rx="1"/><rect width="9" height="7" x="3" y="14" rx="1"/><rect width="5" height="7" x="16" y="14" rx="1"/>"#,
        "Contrast" => r#"<circle cx="12" cy="12" r="10"/><path d="M12 18a6 6 0 0 0 0-12v12z"/>"#,
        "Wand" => {
            r#"<path d="m21.64 3.64-1.28-1.28a1.21 1.21 0 0 0-1.72 0L2.36 18.64a1.21 1.21 0 0 0 0 1.72l1.28 1.28a1.2 1.2 0 0 0 1.72 0L21.64 5.36a1.2 1.2 0 0 0 0-1.72"/><path d="m14 7 3 3"/><path d="M5 6v4"/><path d="M19 14v4"/><path d="M10 2v2"/><path d="M7 8H3"/><path d="M21 16h-4"/><path d="M11 3H9"/>"#
        }
        "Save" => r#"<path d="M15.2 3a2 2 0 0 1 1.4.6l3.8 3.8a2 2 0 0 1 .6 1.4V19a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z"/><path d="M17 21v-7a1 1 0 0 0-1-1H8a1 1 0 0 0-1 1v7"/><path d="M7 3v4a1 1 0 0 0 1 1h7"/>"#,
        "Grid" => r#"<rect width="18" height="18" x="3" y="3" rx="2"/><path d="M3 9h18"/><path d="M3 15h18"/><path d="M9 3v18"/><path d="M15 3v18"/>"#,
        "Sun" => {
            r#"<circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/>"#
        }
        "Stop" => r#"<rect fill="currentColor" stroke="none" x="5" y="5" width="14" height="14" rx="2.5"/>"#,
        "Run" => r#"<path fill="currentColor" stroke-width="3" d="M6 4 L20 12 L6 20 Z"/>"#,
        "Moon" => r#"<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/>"#,
        "Languages" => r#"<path d="m5 8 6 6"/><path d="m4 14 6-6 2-3"/><path d="M2 5h12"/><path d="M7 2h1"/><path d="m22 22-5-10-5 10"/><path d="M14 18h6"/>"#,
        "SunMoon" => {
            r#"<path d="M12 8a2.83 2.83 0 0 0 4 4 4 4 0 1 1-4-4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.9 4.9 1.4 1.4"/><path d="m17.7 17.7 1.4 1.4"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.3 17.7-1.4 1.4"/><path d="m19.1 4.9-1.4 1.4"/>"#
        }
        "Type" => r#"<polyline points="4 7 4 4 20 4 20 7"/><line x1="9" x2="15" y1="20" y2="20"/><line x1="12" x2="12" y1="4" y2="20"/>"#,
        "Layers" => {
            r#"<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/><path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/><path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/>"#
        }
        "Mountain" => r#"<path d="m8 3 4 8 5-5 5 15H2L8 3z"/>"#,
        "Images" => r#"<path d="M18 22H4a2 2 0 0 1-2-2V6"/><path d="m22 13-1.296-1.296a2.41 2.41 0 0 0-3.408 0L11 18"/><circle cx="12" cy="8" r="2"/><rect width="16" height="16" x="6" y="2" rx="2"/>"#,
        "ImageText" => r#"<rect width="18" height="18" x="3" y="3" rx="2" ry="2"/><circle cx="9" cy="9" r="2"/><path d="m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21"/>"#,
        "Repaint" => {
            r#"<path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/><path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/><path d="m9.06 13.9 5.07-5.06a1.85 1.85 0 1 1 2.6 2.62L11.67 16.5"/><path d="M8.5 15c-.83 0-1.5.67-1.5 1.5 0 .66-1 .76-1 1 .5.5 1.24 1 2 1 1.1 0 2-.9 2-2a1.5 1.5 0 0 0-1.5-1.5z"/>"#
        }
        "Pencil" => r#"<path d="M21.174 6.812a1 1 0 0 0-3.986-3.987L3.842 16.174a2 2 0 0 0-.5.83l-1.321 4.352a.5.5 0 0 0 .623.622l4.353-1.32a2 2 0 0 0 .83-.497z"/><path d="m15 5 4 4"/>"#,
        "Sliders" => {
            r#"<line x1="21" x2="14" y1="4" y2="4"/><line x1="10" x2="3" y1="4" y2="4"/><line x1="21" x2="12" y1="12" y2="12"/><line x1="8" x2="3" y1="12" y2="12"/><line x1="21" x2="16" y1="20" y2="20"/><line x1="12" x2="3" y1="20" y2="20"/><line x1="14" x2="14" y1="2" y2="6"/><line x1="8" x2="8" y1="10" y2="14"/><line x1="16" x2="16" y1="18" y2="22"/>"#
        }
        "Sparkles" => {
            r#"<path d="M9.937 15.5A2 2 0 0 0 8.5 14.063l-6.135-1.582a.5.5 0 0 1 0-.962L8.5 9.936A2 2 0 0 0 9.937 8.5l1.582-6.135a.5.5 0 0 1 .963 0L14.063 8.5A2 2 0 0 0 15.5 9.937l6.135 1.581a.5.5 0 0 1 0 .964L15.5 14.063a2 2 0 0 0-1.437 1.437l-1.582 6.135a.5.5 0 0 1-.963 0z"/>"#
        }
        "Invert" => r#"<path d="M12 3a9 9 0 1 0 0 18Z"/><circle cx="12" cy="12" r="9"/>"#,
        "Dices" => r#"<rect width="12" height="12" x="2" y="10" rx="2" ry="2"/><path d="m17.92 14 3.5-3.5a2.24 2.24 0 0 0 0-3l-5-4.92a2.24 2.24 0 0 0-3 0L10 6"/><path d="M6 18h.01"/><path d="M10 14h.01"/><path d="M15 6h.01"/><path d="M18 9h.01"/>"#,
        "SquarePlus" => r#"<rect width="18" height="18" x="3" y="3" rx="2"/><path d="M8 12h8"/><path d="M12 8v8"/>"#,
        "Upscale" => r#"<path d="M12 3H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7"/><path d="M14 15H9v-5"/><path d="M16 3h5v5"/><path d="M21 3 9 15"/>"#,
        "PaintBucket" => {
            r#"<path d="m19 11-8-8-8.6 8.6a2 2 0 0 0 0 2.8l5.2 5.2c.8.8 2 .8 2.8 0L19 11Z"/><path d="m5 2 5 5"/><path d="M2 13h15"/><path d="M22 20a2 2 0 1 1-4 0c0-1.6 1.7-2.4 2-4 .3 1.6 2 2.4 2 4Z"/>"#
        }
        "Pipette" => r#"<path d="m2 22 1-1h3l9-9"/><path d="M3 21v-3l9-9"/><path d="m15 6 3.4-3.4a2.1 2.1 0 1 1 3 3L18 9l.4.4a2.1 2.1 0 1 1-3 3l-3.8-3.8a2.1 2.1 0 1 1 3-3l.4.4Z"/>"#,
        _ => r#"<circle cx="12" cy="12" r="9"/>"#,
    }
}

/// One of the app's own icons in a colour: its cache key and SVG document.
type SvgDoc = Rc<(String, String)>;

thread_local! {
    /// The icons drawn so far (a few dozen, each in a few colours): every frame draws them again.
    static SVG_DOCS: RefCell<HashMap<(&'static str, [u8; 4]), SvgDoc>> = RefCell::default();
}

fn svg_doc(name: &'static str, color: Color) -> SvgDoc {
    let of = (name, [color.r, color.g, color.b, color.a]);
    SVG_DOCS.with(|docs| docs.borrow_mut().entry(of).or_insert_with(|| Rc::new(make_svg_doc(name, color))).clone())
}

fn make_svg_doc(name: &str, color: Color) -> (String, String) {
    let hex = format!("#{:02x}{:02x}{:02x}", color.r, color.g, color.b);
    let opacity = color.a as f32 / 255.0;
    let key = format!("korat-{name}-{hex}-{:.2}", opacity);
    let doc = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" color="{hex}" stroke="{hex}" stroke-opacity="{opacity:.3}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{}</svg>"#,
        svg_paths(name)
    );
    (key, doc)
}

/// One of the app's own icons, drawn in `color`.
/// An icon as how much of each pixel it covers, `px` by `px` of them (none: there is no such icon).
#[cfg(feature = "phone")]
pub fn icon_mask(name: &str, px: u32) -> Option<Vec<u8>> {
    let body = match fluent::lucide::ICONS.binary_search_by(|(n, _)| (*n).cmp(name)) {
        Ok(i) => fluent::lucide::ICONS[i].1,
        Err(_) => svg_paths(name),
    };
    if body.is_empty() {
        return None;
    }
    let doc = format!(r##"<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#000" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{body}</svg>"##);
    let (rgba, ..) = fluent::svg_image(&doc, px, px)?;
    Some(rgba.chunks_exact(4).map(|p| p[3]).collect())
}

pub fn svg(name: &'static str, size: f32, color: Color) -> E {
    custom::<App>(move |_, ui, r| paint_svg(ui, name, r.x + r.w * 0.5, r.y + r.h * 0.5, size, color)).size(size, size).shrink0().pass_through()
}

/// One of the app's own icons painted centred on (cx, cy), as `Ui::named_icon` paints lucide's.
pub fn paint_svg(ui: &mut fluent::Ui<'_>, name: &'static str, cx: f32, cy: f32, size: f32, color: Color) {
    let doc = svg_doc(name, color);
    ui.svg_icon(&doc.0, &doc.1, cx, cy, size);
}

/// A dropdown of two levels: the groups on the left, the items of the group under the pointer on the right. `groups`:
/// (group, [(item, value)]); `selected`: (group, item). Picking an item hands its value to `on_pick`.
pub fn cascade_select(key: impl Hash, groups: Vec<(String, Vec<(String, String)>)>, selected: Option<(usize, usize)>, on_pick: impl Fn(&mut App, String) + 'static) -> E {
    let t = theme();
    let k = hash_key(key);
    let open = use_state(("korat-cascade-open", k), || false);
    let hover = use_state(("korat-cascade-group", k), || usize::MAX);
    let anchor = hash_key(("korat-cascade", k));
    let label = selected.and_then(|(g, i)| Some(format!("{} · {}", groups.get(g)?.0, groups[g].1.get(i)?.0))).unwrap_or_else(|| "选择…".into());
    let is_open = open.get();
    let toggle = open.clone();
    let reset = hover.clone();
    let mut trigger = row()
        .key(anchor)
        .items_center()
        .justify_between()
        .gap(8.0)
        .h(30.0)
        .px(10.0)
        .radius(6.0)
        .bg(t.control_fill)
        .hover_bg(t.control_fill_hover)
        .choice_box(is_open)
        .on_click(move |_: &mut App| {
            toggle.update(|v| *v = !*v);
            reset.set(usize::MAX);
        })
        .role(Role::ComboBox)
        .aria_expanded(is_open)
        .child(text(label).ty(BODY_SMALL).color(t.text_primary).ellipsis().flex1())
        .child(icon("ChevronDown", 10.0).color(t.text_secondary));
    if is_open {
        let at = match hover.get() {
            g if g < groups.len() => g,
            _ => selected.map(|(g, _)| g).unwrap_or(0),
        };
        let row_of = |words: String, on: bool| row().items_center().gap(8.0).h(30.0).px(8.0).radius(6.0).hover_bg(t.subtle_hover).when(on, |e| e.bg(t.subtle_hover)).child(text(words).ty(BODY_SMALL).color(t.text_primary).ellipsis().flex1());
        let mut left = col().p(4.0).min_w(140.0).role(Role::Menu);
        for (gi, (name, _)) in groups.iter().enumerate() {
            let (h1, h2) = (hover.clone(), hover.clone());
            left = left.child(
                row_of(name.clone(), gi == at)
                    .key(("korat-cascade-g", k, gi))
                    .role(Role::MenuItem)
                    .on_hover_change(move |_: &mut App, on| {
                        if on {
                            h1.set(gi);
                        }
                    })
                    .on_click(move |_: &mut App| h2.set(gi))
                    .child(icon("ChevronRight", 12.0).color(t.text_secondary)),
            );
        }
        let on_pick = Rc::new(on_pick);
        let mut right = col().p(4.0).min_w(200.0).role(Role::Menu);
        for (ii, (name, value)) in groups.get(at).map(|g| g.1.clone()).unwrap_or_default().into_iter().enumerate() {
            let (f, close) = (on_pick.clone(), open.clone());
            let on = selected == Some((at, ii));
            let mut r = row_of(name, false).key(("korat-cascade-i", k, at, ii)).role(Role::MenuItemRadio).aria_checked(on).on_click(move |app: &mut App| {
                close.set(false);
                f(app, value.clone());
                repaint();
            });
            if on {
                r = r.child(icon("Check", 12.0).color(t.accent));
            }
            right = right.child(r);
        }
        let dismiss = open.clone();
        let panel =
            flyout_panel::<App>().key(("korat-cascade-panel", k)).child(row().items_start().child(left).child(div().w(1.0).self_stretch().bg(t.divider)).child(right)).popover(anchor, Side::Below, Align::Start, 4.0, move |_| dismiss.set(false));
        trigger = trigger.child(panel);
    }
    trigger
}
