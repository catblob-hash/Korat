//! How the viewer shows a picture, which is the viewer's alone: neither the picture's file nor a node knows of it. One of light (HDR) as bright
//! as one likes, in stops up and down from its own look, to see what is in a sun or in a shadow, until another is shown; one twice as wide as
//! high whole, or from within (a panorama), and so the next one too.

use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use fluent::Color;

use super::el::*;
use super::widgets::{E, photo_tool};
use crate::app::App;
use crate::light::{self, Light};
use crate::pics::{self, Pic};

/// How many stops a press is, and there are at most either way.
const STEP: f32 = 0.5;
const MOST: f32 = 16.0;

struct Lit {
    path: PathBuf,
    ev: f32,
    /// (none: not read yet; it is, once it is to be shown otherwise)
    light: Option<Arc<Light>>,
    /// The picture as it was last made, and for which stops.
    made: Option<(f32, Pic)>,
    busy: bool,
}

thread_local! {
    static WITHIN: Cell<bool> = const { Cell::new(false) };
    static LIT: RefCell<Option<Lit>> = const { RefCell::new(None) };
}

/// Whether panoramas are looked at from within.
pub fn within() -> bool {
    WITHIN.get()
}

pub fn look_within(on: bool) {
    WITHIN.set(on);
    repaint();
}

fn with_of<R>(path: &Path, f: impl FnOnce(&mut Lit) -> R) -> Option<R> {
    LIT.with(|l| l.borrow_mut().as_mut().filter(|l| l.path == path).map(f))
}

/// Forgets the picture there was, unless it is this one.
pub fn only(path: Option<&Path>) {
    let old = LIT.with(|l| l.borrow_mut().take_if(|l| Some(l.path.as_path()) != path));
    if let Some((_, pic)) = old.and_then(|l| l.made) {
        pic.release();
    }
}

pub fn stops(path: &Path) -> f32 {
    with_of(path, |l| l.ev).unwrap_or(0.0)
}

fn step(path: &Path, by: f32) {
    if with_of(path, |l| l.ev = (l.ev + by).clamp(-MOST, MOST)).is_none() {
        only(None);
        LIT.with(|l| *l.borrow_mut() = Some(Lit { path: path.to_owned(), ev: by, light: None, made: None, busy: false }));
    }
    repaint();
}

/// The picture to draw in place of `own`, its look: until one is made, the last there was.
pub fn picture(app: &App, path: &Path, own: Pic) -> Pic {
    let (now, ask) = with_of(path, |l| {
        if l.ev == 0.0 {
            return (own, None);
        }
        let ask = (!l.busy && l.made.is_none_or(|m| m.0 != l.ev)).then(|| (l.light.clone(), l.ev));
        l.busy |= ask.is_some();
        (l.made.map_or(own, |m| m.1), ask)
    })
    .unwrap_or((own, None));
    if let Some((light, ev)) = ask {
        let path = path.to_owned();
        app.spawn(move |task| {
            let light = light.or_else(|| std::fs::read(&path).ok().and_then(|b| light::read(&b)?.ok()).map(Arc::new));
            let made = light.as_ref().map(|l| pics::of_rgba(l.look(ev), pics::FULL, None));
            task.post(move |_| {
                // (a file that is gone: its look stays, whatever is asked for)
                let kept = with_of(&path, |l| {
                    l.light = light;
                    l.busy = made.is_none();
                    made.map(|pic| l.made.replace((ev, pic)))
                });
                match kept {
                    Some(old) => old.flatten().into_iter().for_each(|(_, pic)| pic.release()),
                    None => made.into_iter().for_each(Pic::release),
                }
                repaint();
            });
        });
    }
    now
}

/// What the viewer's bar has for it: darker, how many stops, brighter.
pub fn tools(path: &Path) -> E {
    let (down, up) = (path.to_owned(), path.to_owned());
    let ev = stops(path);
    let said = if ev == 0.0 { "0 EV".to_owned() } else { format!("{ev:+} EV") };
    row()
        .gap(2.0)
        .items_center()
        .child(photo_tool("korat-expose-down", "Minus", "调暗").on_click(move |_: &mut App| step(&down, -STEP)))
        .child(row().w(58.0).center().child(raw_text(said).ty(fluent::theme::CAPTION).color(Color::argb(0xB3FFFFFF)).nowrap()))
        .child(photo_tool("korat-expose-up", "Plus", "调亮").on_click(move |_: &mut App| step(&up, STEP)))
}
