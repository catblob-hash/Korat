//! What the painters of the editors have in common: one bar over what is painted (the tools, the size, back and forward, clear at the end),
//! a line under it that says what there is of it, one set of keys, and, over a picture, the way it is looked at: the wheel zooms about the
//! pointer, the space bar held or the middle button moves it, the end of the line under it says how large it is and fits it again.

use super::el::*;
use fluent::theme::*;
use fluent::ui::{CursorKind, Input};
use fluent::{Key, KeyPress, Rect, Ui, rect};

use crate::app::{App, Tool};
use crate::brand::palette;
use crate::form::Page;
use crate::graph::{self, EditorKind};

use super::flow;
use super::widgets::{E, button_dim, fit, tool};

/// A value's steps back and forward, for what an editor holds itself.
pub struct Steps<T> {
    now: Option<T>,
    past: Vec<T>,
    future: Vec<T>,
}

impl<T> Default for Steps<T> {
    fn default() -> Self {
        Steps { now: None, past: Vec::new(), future: Vec::new() }
    }
}

impl<T: Clone + PartialEq> Steps<T> {
    /// A change is over: what it was before is a step to go back by. (The first time: where it starts.)
    pub fn take(&mut self, now: &T) {
        if self.now.as_ref() == Some(now) {
            return;
        }
        if let Some(was) = self.now.replace(now.clone()) {
            self.past.push(was);
            if self.past.len() > 100 {
                self.past.remove(0);
            }
            self.future.clear();
        }
    }

    /// Whether it was told where the value starts.
    pub fn is_new(&self) -> bool {
        self.now.is_none()
    }

    pub fn can(&self, back: bool) -> bool {
        !(if back { &self.past } else { &self.future }).is_empty()
    }

    pub fn go(&mut self, back: bool) -> Option<T> {
        let to = (if back { &mut self.past } else { &mut self.future }).pop()?;
        if let Some(was) = self.now.replace(to.clone()) {
            (if back { &mut self.future } else { &mut self.past }).push(was);
        }
        Some(to)
    }
}

// ---------------------------------------------------------------- back and forward

fn kind(app: &App) -> Option<EditorKind> {
    app.graph.editor.as_ref().map(|e| e.kind)
}

/// Whether the editor open has a step back (or forward again) to take.
fn can(app: &App, back: bool) -> bool {
    match kind(app) {
        Some(EditorKind::Mask) => app.media.get(&Page::Inpaint).and_then(|m| m.mask.as_ref()).is_some_and(|p| p.can(back)),
        Some(EditorKind::Layout) => app.graph.editor.as_ref().is_some_and(|e| e.boxes.can(back)),
        Some(_) => graph::can_in_editor(app, back),
        None => false,
    }
}

/// A step back in the editor open, or forward again.
pub fn go(app: &mut App, back: bool) {
    match kind(app) {
        Some(EditorKind::Mask) => {
            if let Some(p) = app.media(Page::Inpaint).mask.as_mut() {
                p.go(back);
            }
        }
        Some(EditorKind::Layout) => super::canvas::go(app, back),
        Some(_) => graph::go_in_editor(app, back),
        None => {}
    }
    repaint();
}

/// The two buttons of it.
pub fn steps(app: &App) -> E {
    let one = |key, icon, tip, back: bool| button_dim(can(app, back), tool(key, icon, tip, 30.0, 15.0).on_click(move |app: &mut App| go(app, back)));
    row().key("korat-painter-steps").gap(2.0).items_center().shrink0().child(one("korat-painter-undo", "Undo2", "撤销（⌘Z）", true)).child(one("korat-painter-redo", "Redo2", "重做（⌘⇧Z）", false))
}

// ---------------------------------------------------------------- the bar

fn sep() -> E {
    div().w(1.0).h(18.0).mx(5.0).shrink0().bg(theme().divider)
}

/// The bar of a painter: its tools, their size, back and forward, what else it does at once, and at its end what clears it (none: there is
/// nothing to clear).
pub fn bar(app: &App, tools: Vec<E>, size: Option<E>, more: Vec<E>, clear: Option<E>) -> E {
    let mut b = row().key("korat-painter-bar").w_full().shrink0().min_h(42.0).py(4.0).gap(2.0).gap_y(4.0).items_center().wrap();
    let any = !tools.is_empty() || size.is_some();
    b = b.children(tools);
    if let Some(size) = size {
        b = b.child(size.ml(6.0));
    }
    b = b.children(any.then(sep)).child(steps(app));
    if !more.is_empty() {
        b = b.child(sep()).children(more);
    }
    b.child(spacer()).children(clear)
}

/// The line under what is painted: what there is to say of it, and how large it is shown.
pub fn foot(said: Vec<E>, zoom: Option<E>) -> E {
    row().key("korat-painter-foot").w_full().h(40.0).shrink0().px(16.0).gap(12.0).items_center().border_top(theme().divider).children(said).child(spacer()).children(zoom)
}

/// The painter: its bar, what is painted over all the room there is, the line under it.
pub fn frame(key: &'static str, bar: E, stage: E, foot: E) -> E {
    // (a point off the dialog's sides: its line runs there)
    let stage = row().w_full().flex1().min_h(0.0).px(1.0).items_stretch().child(stage);
    col().key(key).w_full().h_full().child(bar.px(12.0).border_bottom(theme().divider)).child(stage).child(foot)
}

/// The button that clears it all.
pub fn clear(on: impl Fn(&mut App) + 'static) -> E {
    button("清除").key("korat-painter-clear").on_click(on)
}

/// A number typed into a painter's bar, taken as it is typed where it reads as one in `min..=max`.
pub fn number(key: &'static str, value: String, unit: Option<&'static str>, (min, max): (f64, f64), on: impl Fn(&mut App, f64) + 'static) -> E {
    let f = field::<App>(key, value)
        .ty(CAPTION)
        .align_end()
        .select_on_focus(true)
        .only(|c| c.is_ascii_digit() || c == '.')
        // (Enter: the keyboard is the painter's again)
        .on_submit(|_, _| focus_request_id(0))
        .on_change(move |app, s| {
            if let Ok(v) = s.trim().parse::<f64>()
                && (min..=max).contains(&v)
            {
                on(app, v);
                repaint();
            }
        })
        .build();
    let mut r = row().gap(6.0).items_center().shrink0().child(div().w(58.0).child(f));
    if let Some(u) = unit {
        r = r.child(raw_text(u).ty(CAPTION).color(theme().text_tertiary));
    }
    r
}

// ---------------------------------------------------------------- the keys

/// A key while an editor is open (true: it was one of these). Nothing of the canvas under it hears them.
pub fn keys(app: &mut App, press: &KeyPress) -> bool {
    let Some(kind) = kind(app) else { return false };
    if press.cmd && press.key == Key::Enter {
        graph::close_editor(app);
        return true;
    }
    if text_input_focused() {
        return false;
    }
    match press.key {
        Key::Char('z') if press.cmd && !press.shift => go(app, true),
        // (⌘X too: as on the canvas)
        Key::Char('z' | 'x') if press.cmd => go(app, false),
        Key::Char('0') if press.cmd => look(app, |s, _| s.fit()),
        Key::Char(c @ ('[' | ']')) if !press.cmd && !press.alt => {
            let up = c == ']';
            if kind != EditorKind::Mask {
                return false;
            }
            super::canvas::step_brush(app, up);
        }
        Key::Char(c @ ('b' | 'e')) if !press.cmd && !press.alt => {
            let erase = c == 'e';
            if kind != EditorKind::Mask {
                return false;
            }
            app.media(Page::Inpaint).tool = if erase { Tool::Erase } else { Tool::Brush };
        }
        Key::Delete | Key::Backspace if kind == EditorKind::Layout => super::canvas::remove_selected(app),
        _ => return false,
    }
    repaint();
    true
}

// ---------------------------------------------------------------- a picture and how it is looked at

/// Where a picture is seen from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sight {
    /// Points a pixel of the picture takes (none: as large as fits).
    zoom: Option<f32>,
    /// What of the picture is in the stage's middle, in shares of it.
    mid: (f32, f32),
    /// Moved by the hand: the middle it had when that took hold of it.
    hold: Option<(f32, f32)>,
    /// The button that is down: the others say nothing meanwhile.
    button: Option<MouseKey>,
    /// The picture's size.
    natural: (f32, f32),
}

impl Default for Sight {
    fn default() -> Self {
        Sight { zoom: None, mid: (0.5, 0.5), hold: None, button: None, natural: (1.0, 1.0) }
    }
}

const STAGE: &str = "korat-painter-stage";

/// The room around a picture that fits.
const EDGE: (f32, f32) = (16.0, 14.0);
/// What the wheel and the buttons step through, in points a pixel.
const LEVELS: [f32; 32] = [0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.25, 0.33, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 24.0, 32.0];

impl Sight {
    fn fitting(&self, r: Rect) -> f32 {
        fit(self.natural, (r.w - EDGE.0 * 2.0).max(32.0), (r.h - EDGE.1 * 2.0).max(32.0)).0 / self.natural.0.max(1.0)
    }

    fn scale(&self, r: Rect) -> f32 {
        self.zoom.unwrap_or_else(|| self.fitting(r))
    }

    /// Where the picture is, in the stage `r`.
    pub fn place(&self, r: Rect) -> Rect {
        let z = self.scale(r);
        let (w, h) = (self.natural.0 * z, self.natural.1 * z);
        rect(r.x + r.w * 0.5 - self.mid.0 * w, r.y + r.h * 0.5 - self.mid.1 * h, w, h)
    }

    fn fit(&mut self) {
        (self.zoom, self.mid, self.hold) = (None, (0.5, 0.5), None);
    }

    /// `z` points a pixel, what is at `(x, y)` staying there.
    fn zoom_about(&mut self, r: Rect, z: f32, (x, y): (f32, f32)) {
        let fits = self.fitting(r);
        let z = z.clamp((fits * 0.5).min(0.1), 32.0f32.max(fits * 2.0));
        let was = self.place(r);
        let at = ((x - was.x) / was.w.max(1e-3), (y - was.y) / was.h.max(1e-3));
        let (w, h) = (self.natural.0 * z, self.natural.1 * z);
        self.zoom = Some(z);
        self.mid = ((at.0 - (x - r.x - r.w * 0.5) / w).clamp(0.0, 1.0), (at.1 - (y - r.y - r.h * 0.5) / h).clamp(0.0, 1.0));
    }

    fn step(&mut self, r: Rect, n: i32, about: (f32, f32)) {
        let z = flow::step_in(&LEVELS, self.scale(r), n);
        self.zoom_about(r, z, about);
    }

    fn moved(&mut self, r: Rect, from: (f32, f32), (dx, dy): (f32, f32)) {
        let at = self.place(r);
        self.mid = ((from.0 - dx / at.w.max(1.0)).clamp(0.0, 1.0), (from.1 - dy / at.h.max(1.0)).clamp(0.0, 1.0));
    }
}

/// Looks at the picture another way.
fn look(app: &mut App, f: impl FnOnce(&mut Sight, Rect)) {
    if let (Some(e), Some(r)) = (app.graph.editor.as_mut(), rect_of(STAGE)) {
        f(&mut e.sight, r);
        repaint();
    }
}

/// Where the picture being painted is in the window.
#[cfg(test)]
pub fn shown(app: &App) -> Option<Rect> {
    Some(app.graph.editor.as_ref()?.sight.place(rect_of(STAGE)?))
}

/// The wheel over the picture, before the frame is built: it zooms about the pointer as on the canvas (a trackpad's two fingers move it, when
/// set so).
pub fn pre_frame(app: &mut App, input: &mut Input) {
    let (sx, sy) = (input.scroll_x, input.scroll);
    if (sx, sy) == (0.0, 0.0) || app.dialog.is_some() || app.viewer.is_some() || !kind(app).is_some_and(|k| matches!(k, EditorKind::Mask | EditorKind::Marks)) {
        return;
    }
    let (Some(r), Some(p)) = (rect_of(STAGE), input.pointer) else { return };
    if !r.contains(p.0, p.1) {
        return;
    }
    let pans = input.scroll_is_pixels && app.saved.trackpad_pans && !input.zoom_modifier;
    let smooth = input.scroll_is_pixels;
    look(app, |s, r| {
        if pans {
            s.moved(r, s.mid, (sx, sy));
        } else if smooth {
            s.zoom_about(r, s.scale(r) * (sy * flow::ZOOM_PER_PX).exp(), p);
        } else if sy != 0.0 {
            let n = (sy.abs() / fluent::ui::WHEEL_NOTCH).round().clamp(1.0, 3.0) as i32;
            s.step(r, if sy > 0.0 { n } else { -n }, p);
        }
    });
    (input.scroll, input.scroll_x) = (0.0, 0.0);
}

/// Where the pointer is, when it is over the picture's stage with nothing else there and does not move it: where a brush shows.
pub fn pointer_on(app: &App, ui: &Ui<'_>) -> Option<(f32, f32)> {
    let p = ui.input.pointer?;
    let s = &app.graph.editor.as_ref()?.sight;
    let over = |key: &str| rect_of(key).is_some_and(|r| r.contains(p.0, p.1));
    (s.hold.is_none() && (s.button.is_some() || over(STAGE) && !super::space()) && app.dialog.is_none()).then_some(p)
}

/// Whether the right button is down on the picture.
pub fn right_held(app: &App) -> bool {
    app.graph.editor.as_ref().is_some_and(|e| e.sight.button == Some(MouseKey::Right))
}

/// How far a press may go, in points, and still be a click.
pub const STILL: f32 = 3.0;

/// What the pointer does to the picture under it.
#[derive(Clone, Copy, Debug)]
pub struct Press {
    pub phase: Phase,
    pub right: bool,
    /// Where, in pixels of the picture (it may be beside it), and how many points one takes.
    pub at: (f32, f32),
    pub scale: f32,
    /// How far from where it came down, in points.
    pub far: f32,
}

type Draw = Box<dyn Fn(&mut App, &mut Ui<'_>, Rect)>;

/// The picture of `natural` size on its stage, all the room there is: `draws` paint it and then what is on it, where it is seen; `hears` gets
/// every press that does not move it.
pub fn stage(app: &mut App, natural: (u32, u32), draws: [Draw; 2], hears: impl Fn(&mut App, Press) + 'static) -> E {
    let Some(e) = app.graph.editor.as_mut() else { return col() };
    e.sight.natural = (natural.0.max(1) as f32, natural.1.max(1) as f32);
    let sight = e.sight;
    let cursor = if sight.hold.is_some() { CursorKind::Grabbing } else if super::space() { CursorKind::Grab } else { CursorKind::Crosshair };
    let mut s = ground().key(STAGE).cursor(cursor).on_pointer(move |app: &mut App, ev| pointer(app, ev, &hears)).every_button();
    for draw in draws {
        s = s.child(custom::<App>(move |app, ui, r| draw(app, ui, sight.place(r))).absolute().inset(0.0).pass_through());
    }
    s.child(letters())
}

/// While this shows, letters come as they are typed unless a field has the keyboard: a painter's tools have letters, which an input method
/// would compose with.
pub fn letters() -> E {
    let typing = |_: &mut App, ui: &mut Ui<'_>, _: Rect| ui.ime_roman |= !text_input_focused();
    custom::<App>(typing).absolute().inset(0.0).pass_through()
}

/// What everything painted lies on.
pub fn ground() -> E {
    div().flex1().min_w(0.0).h_full().clip().bg(palette().ground)
}

/// How large the picture is shown, a level down and up, and fitted again.
pub fn zoom(app: &App) -> E {
    let shown = app.graph.editor.as_ref().zip(rect_of(STAGE)).map_or(1.0, |(e, r)| e.sight.scale(r));
    let step = |key, icon, tip, n: i32| tool(key, icon, tip, 28.0, 13.0).on_click(move |app: &mut App| look(app, |s, r| s.step(r, n, (r.x + r.w * 0.5, r.y + r.h * 0.5))));
    flow::zoom_steps(
        shown,
        step("korat-painter-zoom-out", "Minus", "缩小", -1),
        step("korat-painter-zoom-in", "Plus", "放大", 1),
        tool("korat-painter-fit", "Maximize", "适应窗口（⌘0）", 28.0, 13.0).on_click(|app: &mut App| look(app, |s, _| s.fit())),
    )
    .key("korat-painter-zoom")
    .tip("滚轮缩放，按住空格或中键拖动平移")
}

fn pointer(app: &mut App, ev: PointerEvent, hears: &impl Fn(&mut App, Press)) {
    let Some(s) = app.graph.editor.as_mut().map(|e| &mut e.sight) else { return };
    match ev.phase {
        Phase::Down if s.button.is_none() => s.button = Some(ev.button),
        Phase::Up if s.button == Some(ev.button) => s.button = None,
        Phase::Move if s.button == Some(ev.button) => {}
        _ => return,
    }
    let by_hand = ev.button == MouseKey::Middle || ev.button == MouseKey::Left && super::space();
    match (ev.phase, s.hold) {
        (Phase::Down, _) if by_hand => {
            s.hold = Some(s.mid);
            return repaint();
        }
        (Phase::Move, Some(from)) => {
            s.moved(ev.rect, from, (ev.dx, ev.dy));
            return repaint();
        }
        (Phase::Up, Some(_)) => {
            s.hold = None;
            return repaint();
        }
        _ => {}
    }
    let at = s.place(ev.rect);
    let scale = at.w / s.natural.0;
    hears(app, Press { phase: ev.phase, right: ev.button == MouseKey::Right, at: ((ev.x - at.x) / scale, (ev.y - at.y) / scale), scale, far: ev.dx.hypot(ev.dy) });
    repaint();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_fits_zooms_about_the_pointer_and_stays_in_reach() {
        let r = rect(100.0, 50.0, 800.0, 600.0);
        let mut s = Sight { natural: (4000.0, 2000.0), ..Sight::default() };
        let at = s.place(r);
        assert!((at.w - 768.0).abs() < 0.01 && (at.h - 384.0).abs() < 0.01 && (at.x - 116.0).abs() < 0.01 && (at.y - 158.0).abs() < 0.01);
        // what is under the pointer stays there
        let p = (300.0, 300.0);
        let under = |s: &Sight| {
            let at = s.place(r);
            ((p.0 - at.x) / at.w, (p.1 - at.y) / at.h)
        };
        let was = under(&s);
        for n in [1, 3, 2, -1] {
            s.step(r, n, p);
            let now = under(&s);
            assert!((was.0 - now.0).abs() < 1e-4 && (was.1 - now.1).abs() < 1e-4, "{was:?} {now:?}");
        }
        // moved as far as one likes, its edge comes no further than the middle
        s.moved(r, s.mid, (1e6, -1e6));
        assert_eq!(s.mid, (0.0, 1.0));
        s.zoom_about(r, 1e9, p);
        assert_eq!(s.zoom, Some(32.0));
        s.fit();
        assert_eq!(s.place(r), at);
        // a picture of a few pixels fits larger than it is, and still goes further
        let mut s = Sight { natural: (8.0, 8.0), ..Sight::default() };
        let fits = s.scale(r);
        assert!(fits > 32.0);
        s.step(r, 1, p);
        assert!(s.scale(r) >= fits);
    }

    #[test]
    fn steps_of_a_value() {
        let mut s = Steps::default();
        s.take(&1);
        assert!(!s.can(true));
        s.take(&2);
        s.take(&2);
        s.take(&3);
        assert_eq!((s.go(true), s.go(true), s.go(true)), (Some(2), Some(1), None));
        assert_eq!(s.go(false), Some(2));
        s.take(&9);
        assert!(!s.can(false));
        assert_eq!(s.go(true), Some(2));
    }
}
