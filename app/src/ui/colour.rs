//! The colour picker of a node's colour option, open under its row: a square of how much colour and how bright, a bar of hues, the colour as
//! it is written, a few basic colours and those picked last. The value follows at once; a drag, a typed colour, a swatch is one step.

use std::cell::Cell;

use super::el::*;
use fluent::theme::*;
use fluent::ui::CursorKind;
use fluent::{ImageId, Rect, Ui, rect};
use serde_json::json;

use crate::app::App;
use crate::graph::{self, ComboOpen, def};
use crate::pics;

use super::widgets::{E, svg_tool};

const W_IN: f32 = 208.0;
const SQUARE_H: f32 = 136.0;
const BAR_H: f32 = 14.0;
const CHIP: f32 = 18.0;
/// How many of the colours picked last are kept: as many as fit beside each other.
const RECENT: usize = 10;
const BASIC: [&str; RECENT] = ["#000000", "#808080", "#ffffff", "#ff0000", "#ff8000", "#ffff00", "#00ff00", "#00ffff", "#0000ff", "#ff00ff"];

// ---------------------------------------------------------------- colours

/// A colour as it is written: `#rgb`, `#rrggbb` or `#rrggbbaa` (the last two digits kept as they are), the `#` or not.
fn read(s: &str) -> Option<([u8; 3], &str)> {
    let h = s.trim();
    let h = h.strip_prefix('#').unwrap_or(h);
    if !h.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let at = |i: usize| u8::from_str_radix(&h[i..i + 2], 16).ok();
    match h.len() {
        3 => Some(([0, 1, 2].map(|i| u8::from_str_radix(&h[i..=i], 16).unwrap_or(0) * 17), "")),
        6 | 8 => Some(([at(0)?, at(2)?, at(4)?], &h[6..])),
        _ => None,
    }
}

/// The colour a text writes, for its swatch.
pub fn of_text(s: &str) -> Option<Color> {
    read(s).map(|([r, g, b], _)| Color { r, g, b, a: 255 })
}

fn write([r, g, b]: [u8; 3], rest: &str) -> String {
    format!("#{r:02x}{g:02x}{b:02x}{rest}")
}

/// Hue (0 to 1), how much of it, how bright.
fn hsv([r, g, b]: [u8; 3]) -> [f32; 3] {
    let [r, g, b] = [r, g, b].map(|v| f32::from(v) / 255.0);
    let (most, least) = (r.max(g).max(b), r.min(g).min(b));
    let d = most - least;
    let h = if d == 0.0 {
        0.0
    } else if most == r {
        ((g - b) / d).rem_euclid(6.0)
    } else if most == g {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    [h / 6.0, if most > 0.0 { d / most } else { 0.0 }, most]
}

fn rgb([h, s, v]: [f32; 3]) -> [u8; 3] {
    let h = h.rem_euclid(1.0) * 6.0;
    [5.0, 3.0, 1.0].map(|n: f32| {
        let k = (n + h).rem_euclid(6.0);
        ((v - v * s * k.min(4.0 - k).clamp(0.0, 1.0)) * 255.0).round() as u8
    })
}

// ---------------------------------------------------------------- the picker

/// What the picker keeps while it is open.
#[derive(Clone)]
struct Pick {
    /// (a grey has no hue of its own: the one it came from stays)
    hsv: [f32; 3],
    /// The value this is of, and the one it opened with.
    of: String,
    was: String,
}

fn value(app: &App, id: u64, key: &str) -> String {
    app.graph.node(id).map(|n| n.text(key)).unwrap_or_default()
}

fn set(app: &mut App, id: u64, key: &str, v: String) {
    graph::set_param(app, id, key, json!(v));
}

/// What is under the pointer is let go of, or the words are typed: a step.
fn step(app: &mut App) {
    app.graph.held = false;
    graph::save(app);
    repaint();
}

/// The picker goes: what was picked is among the colours picked last.
fn close(app: &mut App, (id, key): (u64, &'static str), was: &str) {
    app.graph.combo = None;
    let now = value(app, id, key);
    if app.graph.held {
        step(app);
    }
    if now != was && read(&now).is_some() && !BASIC.contains(&now.as_str()) {
        let kept = &mut app.saved.colours;
        kept.retain(|c| *c != now);
        kept.insert(0, now);
        kept.truncate(RECENT);
        app.save();
    }
    repaint();
}

pub fn picker(app: &App, c: ComboOpen) -> E {
    let (id, key) = (c.id, c.key);
    let Some(wd) = app.graph.node(id).and_then(|n| def(n.op).widgets.iter().find(|w| w.key() == key)) else { return div() };
    let now = value(app, id, key);
    let fresh = |now: &str| Pick { hsv: hsv(read(now).map_or([0, 0, 0], |c| c.0)), of: now.to_owned(), was: now.to_owned() };
    let mut new = false;
    let pick = use_state(("korat-colour", id, key), || {
        new = true;
        fresh(&now)
    });
    // (gone back a step, or another came in)
    if pick.with(|p| p.of != now) {
        pick.update(|p| (p.hsv, p.of) = (hsv(read(&now).map_or([0, 0, 0], |c| c.0)), now.clone()));
    }
    if new {
        focus_request(("field", HEX));
    }
    let at = pick.get();
    let rest = read(&now).map_or("", |c| c.1).to_owned();
    let drag = {
        let (pick, rest) = (pick.clone(), rest.clone());
        move |app: &mut App, ev: PointerEvent, f: &dyn Fn(&mut [f32; 3], f32, f32)| {
            if ev.phase == Phase::Up {
                return step(app);
            }
            app.graph.held = true;
            let share = |v: f32, from: f32, size: f32| ((v - from) / size.max(1.0)).clamp(0.0, 1.0);
            let mut p = pick.get();
            f(&mut p.hsv, share(ev.x, ev.rect.x, ev.rect.w), share(ev.y, ev.rect.y, ev.rect.h));
            p.of = write(rgb(p.hsv), &rest);
            set(app, id, key, p.of.clone());
            pick.set(p);
        }
    };
    let on_square = drag.clone();
    let square = custom::<App>(move |_, ui, r| paint_square(ui, r, at.hsv))
        .key("korat-colour-square")
        .size(W_IN, SQUARE_H)
        .cursor(CursorKind::Crosshair)
        .on_pointer(move |app: &mut App, ev| on_square(app, ev, &|c, x, y| (c[1], c[2]) = (x, 1.0 - y)));
    let hue = at.hsv[0];
    let bar = custom::<App>(move |_, ui, r| paint_hues(ui, r, hue)).key("korat-colour-hue").size(W_IN, BAR_H).cursor(CursorKind::Crosshair).role(Role::Slider).aria_value(f64::from(hue), 0.0, 1.0).on_pointer(move |app: &mut App, ev| {
        // (the last hue is the first again: short of it, so the handle stays where it was put)
        drag(app, ev, &|c, x, _| c[0] = x.min(0.9999))
    });

    // as it is written
    let empty = graph::name_and_rest(wd.label()).1;
    let typed = pick.clone();
    let was = at.was.clone();
    let enter = was.clone();
    let hex = field::<App>(HEX, now.clone())
        .ty(MONO_SMALL)
        .ph("#rrggbb")
        .max_chars(9)
        .only(|c| c.is_ascii_hexdigit() || c == '#')
        .select_on_focus(true)
        .on_change(move |app, s| {
            let v = match read(&s) {
                Some((c, rest)) => write(c, rest),
                None if s.trim().is_empty() && empty.is_some() => String::new(),
                None => return,
            };
            app.graph.held = true;
            typed.update(|p| {
                if let Some((c, _)) = read(&v) {
                    p.hsv = hsv(c);
                }
                p.of = v.clone();
            });
            set(app, id, key, v);
        })
        .on_blur(|app, _| {
            if app.graph.held {
                step(app);
            }
        })
        .on_submit(move |app, _| close(app, (id, key), &enter))
        .build();
    let mut line = row().w(W_IN).gap(8.0).items_center().child(chip(("korat-colour-now", String::new()), &now)).child(div().flex1().min_w(0.0).child(hex));
    if let Some(sample) = SAMPLE {
        line = line.child(svg_tool("korat-colour-sample", "Pipette", "吸管", 28.0, 15.0, false).on_click(move |app: &mut App| {
            let (task, tab) = (app.task(), app.graph.tab);
            let rest = rest.clone();
            sample(Box::new(move |c| {
                let rest = rest.clone();
                task.post(move |app| {
                    app.in_tab(tab, move |app| {
                        set(app, id, key, write(c, &rest));
                        step(app);
                    });
                });
            }));
        }));
    }

    let swatch = |v: String, tip: Option<&'static str>| {
        let to = v.clone();
        let mut e = chip(("korat-colour-chip", v.clone()), &v).cursor(CursorKind::Hand).role(Role::Button).aria_label(if v.is_empty() { tip.unwrap_or_default().to_owned() } else { v });
        if let Some(tip) = tip {
            e = e.tip(tip);
        }
        e.on_click(move |app: &mut App| {
            set(app, id, key, to.clone());
            step(app);
        })
    };
    // (nothing, where the option says what that is: before the basic ones, the last of which gives way)
    let basic = BASIC.iter().map(|c| (*c).to_owned()).filter(|c| empty.is_none() || c != "#ff8000").map(|c| swatch(c, None));
    let gap = (W_IN - CHIP * RECENT as f32) / (RECENT - 1) as f32;
    let chips = || row().w(W_IN).gap(gap).items_center();
    let mut panel = flyout_panel::<App>().key("korat-colour").p(12.0).gap(10.0).child(square).child(bar).child(line).child(chips().children(empty.map(|word| swatch(String::new(), Some(word)))).children(basic));
    if !app.saved.colours.is_empty() {
        panel = panel.child(chips().children(app.saved.colours.iter().take(RECENT).map(|c| swatch(c.clone(), None))));
    }
    panel.popover_at(c.x, c.y, move |app: &mut App| close(app, (id, key), &was))
}

pub const HEX: &str = "korat-colour-hex";

/// A swatch of a colour as it is written (nothing: see-through).
fn chip(key: (&'static str, String), v: &str) -> E {
    let v = v.to_owned();
    div().key(key).size(CHIP, CHIP).shrink0().child(custom::<App>(move |_, ui, r| swatch(ui, r, 4.0, &v)).absolute().inset(0.0).pass_through())
}

/// Paints a colour as it is written in `r`; nothing written is see-through, and what cannot be read a box with a stroke through it.
pub fn swatch(ui: &mut Ui<'_>, r: Rect, radius: f32, v: &str) {
    match of_text(v) {
        Some(c) => ui.fill(r, radius, c),
        None if v.trim().is_empty() => {
            ui.fill(r, radius, Color::rgb(0xFFFFFF));
            let (w, h) = (r.w * 0.5, r.h * 0.5);
            for (x, y, radii) in [(r.x, r.y, [radius, 0.0, 0.0, 0.0]), (r.x + w, r.y + h, [0.0, 0.0, radius, 0.0])] {
                ui.fill_radii(rect(x, y, w, h), radii, Color::rgb(0xB4B8BE));
            }
        }
        None => {
            let c = ui.theme.critical;
            ui.line(r.x + 2.0, r.bottom() - 2.0, r.right() - 2.0, r.y + 2.0, 1.5, c);
        }
    }
    ui.block(r, radius, Color::TRANSPARENT);
}

thread_local! {
    /// The square's picture and the hue it shows; the bar's. (Two small pictures, kept from the first time on.)
    static SQUARE: Cell<Option<(ImageId, u32)>> = const { Cell::new(None) };
    static HUES: Cell<Option<ImageId>> = const { Cell::new(None) };
}

/// The square's pixels a side: between them the screen fills in.
const PX: u32 = 64;

fn paint_square(ui: &mut Ui<'_>, r: Rect, [h, s, v]: [f32; 3]) {
    let shows = h.to_bits();
    let id = match SQUARE.get() {
        Some((id, of)) if of == shows => id,
        was => {
            let id = was.map_or_else(|| fluent::queue_live_image(PX, PX), |w| w.0);
            let last = (PX - 1) as f32;
            let px = (0..PX * PX).flat_map(|i| {
                let [r, g, b] = rgb([h, (i % PX) as f32 / last, 1.0 - (i / PX) as f32 / last]);
                [r, g, b, 255]
            });
            pics::write(id, (0, 0, PX, PX), px.collect());
            SQUARE.set(Some((id, shows)));
            id
        }
    };
    ui.image(id, r, 6.0, 1.0);
    ui.block(r, 6.0, Color::TRANSPARENT);
    let [cr, cg, cb] = rgb([h, s, v]);
    handle(ui, r.x + s * r.w, r.y + (1.0 - v) * r.h, Color { r: cr, g: cg, b: cb, a: 255 });
}

fn paint_hues(ui: &mut Ui<'_>, r: Rect, h: f32) {
    let id = HUES.get().unwrap_or_else(|| {
        let id = fluent::queue_live_image(361, 1);
        let px = (0..=360).flat_map(|i| {
            let [r, g, b] = rgb([i as f32 / 360.0, 1.0, 1.0]);
            [r, g, b, 255]
        });
        pics::write(id, (0, 0, 361, 1), px.collect());
        HUES.set(Some(id));
        id
    });
    ui.image(id, r, r.h * 0.5, 1.0);
    ui.block(r, r.h * 0.5, Color::TRANSPARENT);
    let [cr, cg, cb] = rgb([h, 1.0, 1.0]);
    // (it stays within the bar's round ends)
    handle(ui, (r.x + h * r.w).clamp(r.x + r.h * 0.5, r.right() - r.h * 0.5), r.y + r.h * 0.5, Color { r: cr, g: cg, b: cb, a: 255 });
}

/// Where a colour is: a white ring with its colour in it, seen on any.
fn handle(ui: &mut Ui<'_>, x: f32, y: f32, c: Color) {
    // (over the picture under it, which its layer draws after its boxes)
    ui.layer += 1;
    for (s, c) in [(8.0, Color::rgb(0x000000).with_alpha(0.35)), (7.0, Color::rgb(0xFFFFFF)), (5.0, c)] {
        ui.fill(rect(x - s, y - s, s * 2.0, s * 2.0), s, c);
    }
    ui.layer -= 1;
}

// ---------------------------------------------------------------- the eyedropper

type Sample = fn(Box<dyn Fn([u8; 3])>);

/// Picks a colour anywhere on the screen, where the system has a way to (none: no button for it).
#[cfg(all(target_os = "macos", feature = "desktop"))]
const SAMPLE: Option<Sample> = Some(crate::mac::sample_colour);
#[cfg(not(all(target_os = "macos", feature = "desktop")))]
const SAMPLE: Option<Sample> = None;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colours_read_and_go_there_and_back() {
        assert_eq!(read("#f80"), Some(([255, 136, 0], "")));
        assert_eq!(read(" 1D3557 "), Some(([0x1d, 0x35, 0x57], "")));
        assert_eq!(read("#1d355780"), Some(([0x1d, 0x35, 0x57], "80")));
        for bad in ["", "#", "#12", "#12345", "#1234567", "red", "#ggg"] {
            assert_eq!(read(bad), None, "{bad}");
        }
        assert_eq!(write([1, 171, 255], "80"), "#01abff80");
        // every colour comes back as it was
        for i in 0..4096u32 {
            let c = [i * 7 % 256, i * 31 % 256, i * 101 % 256].map(|v| v as u8);
            assert_eq!(rgb(hsv(c)), c);
        }
        assert_eq!([rgb([0.0, 1.0, 1.0]), rgb([1.0 / 3.0, 1.0, 1.0]), rgb([2.0 / 3.0, 1.0, 1.0]), rgb([0.5, 0.0, 0.5])], [[255, 0, 0], [0, 255, 0], [0, 0, 255], [128, 128, 128]]);
    }
}
