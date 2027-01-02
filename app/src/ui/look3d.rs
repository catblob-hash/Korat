//! The viewer's other half: a file that is no picture (`look`), drawn at the window's size. What has another side is
//! turned by dragging it, moved with Shift held, and brought nearer by the wheel about the pointer; what moves plays, and
//! what sounds, where the system plays it (macOS); a text and a table are read (`pages`). It is drawn off the interface's thread, one picture at a time and always of where things are by then: smaller while
//! they move, as much as this one needs to keep up.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::{el::*, pages};
use korat_parts::audio::Player;
use fluent::{Color, ImageId, Input, Rect, Ui, rect};

use crate::app::App;
use crate::graph::Ty;
use crate::look::{self, Thing};
use crate::mesh::View;
use crate::{pano, pics};

use super::widgets::{E, photo_tool};

/// Degrees a dragged pixel turns.
const TURN: f32 = 0.4;
/// The wheel has to rest this long before the picture is drawn as fine as it gets.
const REST: Duration = Duration::from_millis(160);
/// How long drawing one picture may take while things move.
const PACE: f32 = 28.0;
/// The sizes it is drawn at while things move, by the window's.
const COARSE: [f32; 5] = [1.0, 0.7, 0.5, 0.35, 0.25];

#[derive(Clone, Copy, PartialEq)]
struct Ask {
    view: View,
    at: f32,
    w: u32,
    h: u32,
}

struct Stage {
    ty: Ty,
    path: PathBuf,
    /// (none: being read)
    thing: Option<Result<Arc<Thing>, String>>,
    view: View,
    /// Seconds in; since when it has been going on from there.
    at: f32,
    going: Option<Instant>,
    /// What plays a sound (none: it is not one, or nothing here plays it).
    player: Option<Player>,
    /// Being dragged: the view then, and whether it is moved rather than turned.
    held: Option<(View, bool)>,
    /// When the wheel last turned.
    wheel: Option<Instant>,
    shift: bool,
    rect: Rect,
    tex: Option<(ImageId, u32, u32)>,
    drawn: Option<Ask>,
    busy: bool,
    /// What a picture of the whole size takes (ms), by the last one drawn.
    cost: f32,
}

thread_local! {
    static STAGE: RefCell<Option<Stage>> = const { RefCell::new(None) };
}

fn with<R>(f: impl FnOnce(&mut Stage) -> R) -> Option<R> {
    STAGE.with(|s| s.borrow_mut().as_mut().map(f))
}

/// The same for the file it was started for: another may be on the stage by the time work comes back.
fn with_of<R>(path: &Path, f: impl FnOnce(&mut Stage) -> R) -> Option<R> {
    with(|s| (s.path == path).then(|| f(s))).flatten()
}

impl Stage {
    fn of(ty: Ty, path: &Path) -> Stage {
        Stage { ty, path: path.to_owned(), thing: None, view: look::first(ty), at: 0.0, going: None, player: None, held: None, wheel: None, shift: false, rect: rect(0.0, 0.0, 0.0, 0.0), tex: None, drawn: None, busy: false, cost: 0.0 }
    }
    fn thing(&self) -> Option<&Arc<Thing>> {
        self.thing.as_ref()?.as_ref().ok()
    }
    fn seconds(&self) -> f32 {
        self.thing().map_or(0.0, |t| t.seconds())
    }
    fn sounds(&self) -> bool {
        self.thing().is_some_and(|t| matches!(**t, Thing::Sound(_)))
    }
    /// Whether it is turned about (while it is read: what its kind mostly is).
    fn turns(&self) -> bool {
        self.thing().map_or(look::turns(self.ty), |t| t.turns())
    }
    /// Whether one stands in the middle of it (a panorama), and turns oneself.
    fn within(&self) -> bool {
        self.ty == Ty::Image
    }
    /// Goes on, or stops where it is.
    fn play(&mut self, on: bool) {
        self.at = self.now();
        self.going = on.then(Instant::now);
        if let Some(p) = &self.player {
            if on {
                p.seek(self.at.into());
                p.play();
            } else {
                p.pause();
            }
        }
    }
    fn go_to(&mut self, share: f32) {
        self.at = share.clamp(0.0, 0.999) * self.seconds();
        self.going = self.going.map(|_| Instant::now());
        if let Some(p) = &self.player {
            p.seek(self.at.into());
        }
    }
    /// A sound that came to its end stands at its start.
    fn ended(&mut self) -> bool {
        let over = self.going.is_some_and(|t| t.elapsed() > Duration::from_millis(300)) && self.player.as_ref().is_some_and(|p| !p.is_playing());
        if over {
            (self.at, self.going) = (0.0, None);
        }
        over
    }
    fn now(&self) -> f32 {
        let all = self.seconds();
        if let (Some(p), Some(_)) = (&self.player, self.going) {
            return p.position() as f32;
        }
        match self.going {
            Some(t) if all > 0.0 => (self.at + t.elapsed().as_secs_f32()) % all,
            _ => self.at,
        }
    }
    fn moves(&self) -> bool {
        self.held.is_some() || self.going.is_some() || self.wheel.is_some_and(|t| t.elapsed() < REST)
    }
}

/// Puts a file on the stage, if it is not there.
fn open(app: &App, ty: Ty, path: &Path) {
    if with_of(path, |_| ()).is_some() {
        return;
    }
    leave();
    STAGE.with(|s| *s.borrow_mut() = Some(Stage::of(ty, path)));
    let path = path.to_owned();
    app.spawn(move |task| {
        let thing = Thing::load(ty, &path).map(Arc::new);
        task.post(move |_| {
            with_of(&path, |s| {
                s.thing = Some(thing);
                match s.thing().cloned().as_deref() {
                    // (a sound waits to be asked)
                    Some(Thing::Sound(t)) => s.player = Player::new(&t.wav),
                    _ => s.going = (s.seconds() > 0.0).then(Instant::now),
                }
            });
            repaint();
        });
    });
}

/// Clears the stage: nothing of the file is kept.
pub fn leave() {
    if let Some(s) = STAGE.with(|s| s.borrow_mut().take())
        && let Some((id, ..)) = s.tex
    {
        fluent::release_image(id);
    }
}

/// What there is of the file on the stage.
pub fn facts() -> Vec<String> {
    with(|s| s.thing().map(|t| t.facts())).flatten().unwrap_or_default()
}

/// The wheel over the stage brings what turns nearer, about the pointer; it is used up.
pub fn pre_frame(app: &App, input: &mut Input) {
    if app.viewer.is_none() {
        return;
    }
    if with(|s| s.wheeled(input)) == Some(true) {
        (input.scroll, input.scroll_x) = (0.0, 0.0);
        repaint();
    }
}

impl Stage {
    fn wheeled(&mut self, input: &Input) -> bool {
        self.shift = input.shift;
        let (Some((x, y)), true) = (input.pointer, input.scroll != 0.0 && self.turns()) else { return false };
        if !self.rect.contains(x, y) {
            return false;
        }
        let by = if input.scroll_is_pixels { input.scroll * super::flow::ZOOM_PER_PX } else { input.scroll / fluent::ui::WHEEL_NOTCH * 0.15 };
        let old = self.view.zoom;
        if self.within() {
            self.view.zoom = (old * by.exp()).clamp(0.4, 20.0);
            self.wheel = Some(Instant::now());
            return true;
        }
        self.view.zoom = (old * by.exp()).clamp(0.2, 60.0);
        let least = self.rect.w.min(self.rect.h).max(1.0);
        let p = [(x - self.rect.x - self.rect.w * 0.5) / least, (y - self.rect.y - self.rect.h * 0.5) / least];
        let k = self.view.zoom / old;
        self.view.pan = [0, 1].map(|i| p[i] - (p[i] - self.view.pan[i]) * k);
        self.wheel = Some(Instant::now());
        true
    }

    fn dragged(&mut self, e: PointerEvent) {
        if self.player.is_some() {
            return self.go_to((e.x - e.rect.x) / e.rect.w.max(1.0));
        }
        if !self.turns() {
            return;
        }
        match e.phase {
            Phase::Down => self.held = Some((self.view, self.shift)),
            Phase::Move => {
                let Some((from, moved)) = self.held else { return };
                if self.within() {
                    // (what is under the pointer goes with it)
                    let a = pano::fov(from.zoom) / e.rect.w.min(e.rect.h).max(1.0);
                    (self.view.yaw, self.view.pitch) = ((from.yaw - e.dx * a).rem_euclid(360.0), (from.pitch + e.dy * a).clamp(-90.0, 90.0));
                } else if moved {
                    let least = e.rect.w.min(e.rect.h).max(1.0);
                    self.view.pan = [from.pan[0] + e.dx / least, from.pan[1] + e.dy / least];
                } else {
                    (self.view.yaw, self.view.pitch) = ((from.yaw - e.dx * TURN).rem_euclid(360.0), (from.pitch + e.dy * TURN).clamp(-89.0, 89.0));
                }
            }
            Phase::Up => self.held = None,
        }
    }
}

fn pointer(_: &mut App, e: PointerEvent) {
    with(|s| s.dragged(e));
    repaint();
}

fn reset(_: &mut App) {
    with(|s| s.view = first(s));
    repaint();
}

/// How what is on the stage was looked at first.
fn first(s: &Stage) -> View {
    View { shade: s.view.shade, ev: s.view.ev, ..look::first(s.ty) }
}

/// How many stops brighter a panorama of light is shown.
pub fn expose(ev: f32) {
    with(|s| s.view.ev = ev);
}

/// The picture of the next moment, when the last is there and shows another one.
fn draw_next(app: &App, scale: f32) {
    let next = with(|s| {
        let thing = s.thing()?.clone();
        if s.busy || s.rect.w < 1.0 || s.rect.h < 1.0 {
            return None;
        }
        // (a sound's wave stays as it is while it plays)
        let sounds = s.sounds();
        let k = if s.moves() && !sounds { COARSE.into_iter().find(|k| s.cost * k * k <= PACE).unwrap_or(COARSE[4]) } else { 1.0 };
        let (w, h) = (s.rect.w * scale * k, s.rect.h * scale * k);
        let most = (4096.0 / w.max(h)).min(1.0);
        let ask = Ask { view: s.view, at: if sounds { 0.0 } else { s.now() }, w: (w * most).round().max(1.0) as u32, h: (h * most).round().max(1.0) as u32 };
        if s.drawn == Some(ask) {
            return None;
        }
        s.busy = true;
        Some((thing, ask, k, s.path.clone()))
    });
    let Some((thing, ask, k, path)) = next.flatten() else { return };
    app.spawn(move |task| {
        let began = Instant::now();
        let img = thing.draw(&ask.view, ask.at, ask.w, ask.h);
        let ms = began.elapsed().as_secs_f32() * 1000.0;
        task.post(move |_| {
            with_of(&path, |s| {
                let (w, h) = img.dimensions();
                let id = match s.tex {
                    Some((id, tw, th)) if (tw, th) == (w, h) => id,
                    old => {
                        if let Some((id, ..)) = old {
                            fluent::release_image(id);
                        }
                        fluent::queue_live_image(w, h)
                    }
                };
                pics::write(id, (0, 0, w, h), img.into_raw());
                s.tex = Some((id, w, h));
                (s.drawn, s.busy, s.cost) = (Some(ask), false, ms / (k * k));
            });
            repaint();
        });
    });
}

fn paint(app: &App, ui: &mut Ui<'_>, r: Rect) {
    // (a sheet leaves room for the arrows beside it)
    let turns = with(|s| s.turns()).unwrap_or(true);
    let r = if turns { r } else { rect(r.x + 60.0, r.y + 8.0, (r.w - 120.0).max(1.0), (r.h - 16.0).max(1.0)) };
    with(|s| s.rect = r);
    draw_next(app, ui.scale);
    // (its button was made before this: once more, then)
    if with(Stage::ended) == Some(true) {
        ui.repaint_after(0.0);
    }
    let Some((tex, wheel, played)) = with(|s| {
        (s.tex, s.wheel.filter(|t| t.elapsed() < REST), (s.player.is_some() && (s.at > 0.0 || s.going.is_some())).then(|| (s.now() / s.seconds().max(1e-3), s.going.is_some())))
    }) else {
        return;
    };
    if let Some(t) = wheel {
        ui.repaint_after((REST - t.elapsed().min(REST)).as_secs_f32() + 0.02);
    }
    if let Some((id, w, h)) = tex {
        let k = (r.w / w as f32).min(r.h / h as f32);
        let (w, h) = (w as f32 * k, h as f32 * k);
        let r = rect(r.x + (r.w - w) * 0.5, r.y + (r.h - h) * 0.5, w, h);
        ui.image(id, r, if turns { 0.0 } else { 4.0 }, 1.0);
        // (what is still to come of a sound is dimmer)
        if let Some((far, goes)) = played {
            let x = r.x + r.w * far.clamp(0.0, 1.0);
            ui.fill(rect(x, r.y, r.right() - x, r.h), 0.0, Color::rgb(0x16171B).with_alpha(0.6));
            ui.fill(rect(x - 1.0, r.y, 2.0, r.h), 1.0, Color::rgb(0xFFFFFF));
            if goes {
                ui.repaint_after(1.0 / 30.0);
            }
        }
    }
}

/// How far a motion or a sound is: a line one drags along, and whether it goes on.
fn playing(all: f32) -> E {
    let goes = with(|s| s.going.is_some()).unwrap_or_default();
    let white = Color::rgb(0xFFFFFF);
    let line = custom::<App>(move |_, ui, r| {
        let far = with(|s| s.now()).unwrap_or_default() / all.max(1e-3);
        let y = r.y + r.h * 0.5;
        let x = r.x + r.w * far.clamp(0.0, 1.0);
        ui.fill(rect(r.x, y - 1.5, r.w, 3.0), 1.5, white.with_alpha(0.25));
        ui.fill(rect(r.x, y - 1.5, x - r.x, 3.0), 1.5, white.with_alpha(0.8));
        ui.fill(rect(x - 5.0, y - 5.0, 10.0, 10.0), 5.0, white);
    })
    .size(320.0, 28.0)
    .key("korat-look-time")
    .on_pointer(move |_, e| {
        with(|s| s.go_to((e.x - e.rect.x) / e.rect.w.max(1.0)));
        repaint();
    });
    let play = photo_tool("korat-look-play", if goes { "Pause" } else { "Play" }, if goes { "暂停" } else { "播放" }).on_click(|_: &mut App| {
        play_or_stop();
    });
    row().gap(10.0).items_center().child(play).child(line)
}

/// The way what is on the stage is turned, for a test that drags it.
#[cfg(test)]
pub fn turned() -> Option<View> {
    with(|s| s.view)
}

/// Goes on, or stops (false: nothing on the stage does).
pub fn play_or_stop() -> bool {
    let does = with(|s| {
        let does = s.seconds() > 0.0 && (s.player.is_some() || !s.sounds());
        if does {
            s.play(s.going.is_none());
        }
        does
    });
    repaint();
    does.unwrap_or_default()
}

/// The file at `path`, over all the room there is.
pub fn stage(app: &App, ty: Ty, path: &Path) -> E {
    open(app, ty, path);
    if let Some(Some(p)) = with(|s| s.thing().and_then(|t| if let Thing::Page(p) = &**t { Some(p.clone()) } else { None })) {
        return pages::view(&p);
    }
    let picture = custom::<App>(|app, ui, r| paint(app, ui, r)).key("korat-look").w_full().h_full().on_pointer(pointer).on_double_click(reset);
    let mut s = col().w_full().h_full().child(picture);
    let (wrong, all) = with(|s| (s.thing.as_ref().and_then(|t| t.as_ref().err()).cloned(), if s.sounds() && s.player.is_none() { 0.0 } else { s.seconds() })).unwrap_or_default();
    if let Some(e) = wrong {
        s = s.child(row().absolute().left(0.0).right(0.0).top(0.0).bottom(0.0).center().pass_through().child(text(e).ty(fluent::theme::BODY_SMALL).color(Color::argb(0xB3FFFFFF))));
    }
    if all > 0.0 {
        s = s.child(row().absolute().left(0.0).right(0.0).bottom(8.0).justify_center().child(playing(all)));
    }
    s
}

/// What the viewer's bar has for it: how a mesh is drawn, and back to where one stood.
pub fn tools() -> Vec<E> {
    let Some((mesh, turns, shade, moved)) = with(|s| (s.thing().is_some_and(|t| matches!(**t, Thing::Mesh(_) | Thing::Moving(..))), s.turns(), s.view.shade, s.view != first(s))) else { return Vec::new() };
    let mut v = Vec::new();
    if mesh {
        let white = Color::rgb(0xFFFFFF);
        let mut r = row().key("korat-look-shade").gap(2.0).role(Role::RadioGroup);
        for (i, (name, to)) in look::SHADES.into_iter().enumerate() {
            let on = to == shade;
            r = r.child(
                row()
                    .key(("korat-look-shade", i))
                    .h(28.0)
                    .px(10.0)
                    .center()
                    .radius(7.0)
                    .slides_in(("korat-look-shade", "chosen"))
                    .when(on, |e| e.bg(white.with_alpha(0.2)))
                    .when(!on, |e| e.hover_bg(white.with_alpha(0.1)))
                    .role(Role::RadioButton)
                    .aria_checked(on)
                    .child(text(name).ty(fluent::theme::CAPTION).color(if on { white } else { white.with_alpha(0.7) }).nowrap())
                    .on_click(move |_: &mut App| {
                        with(|s| s.view.shade = to);
                        repaint();
                    }),
            );
        }
        v.push(r);
    }
    if turns && moved {
        v.push(photo_tool("korat-look-reset", "RotateCcw", "重置视图（双击）").on_click(reset));
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stage(ty: Ty) -> Stage {
        Stage { rect: rect(100.0, 50.0, 800.0, 400.0), ..Stage::of(ty, Path::new("a")) }
    }

    #[test]
    fn a_drag_turns_or_moves() {
        let mut s = stage(Ty::Mesh);
        let was = s.view;
        let e = |phase, dx, dy| PointerEvent { phase, button: Default::default(), x: 0.0, y: 0.0, dx, dy, rect: rect(100.0, 50.0, 800.0, 400.0) };
        s.dragged(e(Phase::Down, 0.0, 0.0));
        s.dragged(e(Phase::Move, 50.0, 10.0));
        // (from the press, not added up)
        s.dragged(e(Phase::Move, 100.0, 20.0));
        assert!((s.view.yaw - (was.yaw - 40.0).rem_euclid(360.0)).abs() < 1e-3 && (s.view.pitch - was.pitch - 8.0).abs() < 1e-3 && s.view.pan == was.pan);
        s.dragged(e(Phase::Move, 0.0, 9999.0));
        assert_eq!(s.view.pitch, 89.0);
        s.dragged(e(Phase::Up, 0.0, 0.0));
        assert!(!s.moves());
        let was = s.view;
        s.shift = true;
        s.dragged(e(Phase::Down, 0.0, 0.0));
        s.dragged(e(Phase::Move, 40.0, -20.0));
        assert!((s.view.pan[0] - 0.1).abs() < 1e-6 && (s.view.pan[1] + 0.05).abs() < 1e-6 && (s.view.yaw, s.view.pitch) == (was.yaw, was.pitch));
        // in a panorama what is under the pointer goes with it, however near it is; it is turned, never moved
        let mut s = stage(Ty::Image);
        assert_eq!((s.view.yaw, s.view.pitch), (0.0, 0.0));
        s.shift = true;
        s.dragged(e(Phase::Down, 0.0, 0.0));
        s.dragged(e(Phase::Move, 100.0, 40.0));
        assert!((s.view.yaw - (360.0 - pano::fov(1.0) / 4.0)).abs() < 1e-3 && (s.view.pitch - pano::fov(1.0) / 10.0).abs() < 1e-3 && s.view.pan == [0.0; 2]);
        s.dragged(e(Phase::Move, 0.0, 9999.0));
        assert_eq!(s.view.pitch, 90.0);
        // a sheet does neither
        let mut s = stage(Ty::Midi);
        s.dragged(e(Phase::Down, 0.0, 0.0));
        assert!(s.held.is_none());
    }

    #[test]
    fn the_wheel_is_about_the_pointer() {
        let mut s = stage(Ty::Splat);
        s.view.pan = [0.1, -0.2];
        let mut input = Input { pointer: Some((600.0, 150.0)), scroll: fluent::ui::WHEEL_NOTCH, ..Input::default() };
        // (what is under the pointer, by shares of the shorter side from what is in the middle, larger by the zoom)
        let under = |s: &Stage| [0, 1].map(|i| ([(600.0 - 500.0) / 400.0, (150.0 - 250.0) / 400.0][i] - s.view.pan[i]) / s.view.zoom);
        let was = under(&s);
        assert!(s.wheeled(&input) && s.view.zoom > 1.1 && s.moves());
        assert!(was.iter().zip(under(&s)).all(|(a, b)| (a - b).abs() < 1e-5));
        input.pointer = Some((10.0, 10.0));
        assert!(!s.wheeled(&input));
        assert!(!stage(Ty::Midi).wheeled(&Input { pointer: Some((600.0, 150.0)), scroll: 9.0, ..Input::default() }));
    }
}
