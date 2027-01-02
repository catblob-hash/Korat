//! What just went wrong, or is only worth saying once: a line over the foot of the window that goes by itself. Nothing on the page moves for it, and no
//! page keeps a place for an error of its own.
//!
//! ```ignore
//! toast_error(reason);                              // from any handler
//! toast_note("Left out: …");                        // the same, of no failure
//! toast_action("Retry", |app| retry(app));          // a button on the one said last
//! toast_place("side-panel", None);                  // said by a press in there: shown at its foot
//! toast_while(("probe", id), error.as_deref());     // from a view: a failure it holds, as it appears
//! stack.child(toasts::<App>("Close"));              // once, last of all the window draws
//! ```
//!
//! It stays as long as it takes to read, and longer while the pointer is on it, where its words can be selected and copied.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::*;
use crate::theme::CAPTION;

/// How many are up at once; an older one makes room.
const MOST: usize = 3;
const WIDTH: f32 = 440.0;
/// From the foot of its place, and between two.
const FOOT: f32 = 16.0;
const GAP: f32 = 8.0;

struct Toast {
    number: u64,
    error: bool,
    words: Arc<str>,
    /// Its button, and what that does.
    action: Option<(Arc<str>, OnApp)>,
    /// The place it is shown at the foot of, and what stands there already.
    place: Option<Place>,
    until: Instant,
    held: bool,
}

#[derive(Clone, Copy, PartialEq)]
struct Place {
    of: u64,
    above: Option<u64>,
}

#[derive(Default)]
struct Toasts {
    up: Vec<Toast>,
    places: Vec<Place>,
    said: u64,
    /// What views keep that was said already.
    kept: HashMap<u64, Arc<str>>,
}

thread_local! {
    static TOASTS: RefCell<Toasts> = RefCell::default();
}

fn with<R>(f: impl FnOnce(&mut Toasts) -> R) -> R {
    TOASTS.with(|t| f(&mut t.borrow_mut()))
}

/// Long enough to be read, at an unhurried pace.
fn stays(words: &str, action: bool) -> Duration {
    // (a character of a script without spaces is about a word's half)
    let weight: usize = words.chars().map(|c| if c.is_ascii() { 1 } else { 3 }).sum();
    Duration::from_millis(4000 + 45 * weight.min(300) as u64 + if action { 4000 } else { 0 })
}

fn raise(error: bool, words: Arc<str>) {
    if words.trim().is_empty() {
        return;
    }
    let pressed = with_rt(|rt| rt.press_path.clone());
    with(|t| {
        t.said += 1;
        let place = pressed.iter().find_map(|id| t.places.iter().find(|place| place.of == *id).copied());
        // Said again, it is the same one, up for as long again.
        t.up.retain(|up| up.words != words);
        let until = Instant::now() + stays(&words, false);
        t.up.push(Toast { number: t.said, error, words, action: None, place, until, held: false });
        let over = t.up.len().saturating_sub(MOST);
        t.up.drain(..over);
    });
    repaint();
}

/// Says that something failed.
pub fn toast_error(words: impl Into<Arc<str>>) {
    raise(true, words.into());
}

/// Says something that is no failure, and that nothing on the page shows.
pub fn toast_note(words: impl Into<Arc<str>>) {
    raise(false, words.into());
}

/// Says a failure that a view keeps, as it appears: once, whether its page stays, goes or comes back, and again only once it was gone or is another. Told
/// every frame, with nothing while there is none. Whether it was said just now, for the one that has a button to give it.
pub fn toast_while(key: impl Hash, words: Option<&str>) -> bool {
    let key = hash_key(key);
    let new = with(|t| match words {
        None => {
            t.kept.remove(&key);
            None
        }
        Some(words) if t.kept.get(&key).is_some_and(|said| &**said == words) => None,
        Some(words) => {
            let words = Arc::<str>::from(words);
            t.kept.insert(key, words.clone());
            Some(words)
        }
    });
    let said = new.is_some();
    if let Some(words) = new {
        raise(true, words);
    }
    said
}

/// Gives the one said last a button.
pub fn toast_action<A: 'static>(label: impl Into<Arc<str>>, run: impl Fn(&mut A) + 'static) {
    let run: OnApp = on_app(run);
    with(|t| {
        if let Some(last) = t.up.last_mut() {
            last.until = Instant::now() + stays(&last.words, true);
            last.action = Some((label.into(), run));
        }
    });
}

/// What a press inside `of` makes the page say is shown at the foot of it, over `above` where that stands at its foot. Told every frame it is there.
pub fn toast_place(of: impl Hash, above: Option<u64>) {
    let place = Place { of: hash_key(of), above };
    with(|t| {
        t.places.retain(|known| known.of != place.of);
        t.places.push(place);
    });
}

/// Takes one down.
fn dismiss(number: u64) {
    with(|t| t.up.retain(|up| up.number != number));
    repaint();
}

/// What is up now, the newest last.
pub fn toast_words() -> Vec<String> {
    with(|t| t.up.iter().map(|up| up.words.to_string()).collect())
}

/// Takes them down and answers what they say (`true`: something failed), for a shell that shows them itself.
pub fn take_toasts() -> Vec<(bool, String)> {
    with(|t| t.up.drain(..).map(|up| (up.error, up.words.to_string())).collect())
}

/// Takes them all down.
pub fn clear_toasts() {
    with(|t| t.up.clear());
}

fn toast_key(number: u64) -> (&'static str, u64) {
    ("toast", number)
}

/// The button of the one that says `words`, for tests.
pub fn toast_action_key(words: &str) -> Option<u64> {
    with(|t| t.up.iter().find(|up| &*up.words == words).map(|up| hash_key(("toast-action", up.number))))
}

/// The lines that are up, as layers over everything. `close` names the button that takes one down.
pub fn toasts<A: 'static>(close: &str) -> El<A> {
    let now = Instant::now();
    let t = theme();
    let window = window_size();
    // (as wide as the window: what is in it is only as wide as its words, within that)
    let mut all = div().absolute().inset(0.0).pass_through();
    // (from the newest, which is lowest, up; one stack a place)
    let mut feet: Vec<(Option<Place>, f32)> = Vec::new();
    let shown = with(|toasts| {
        toasts.up.retain(|up| up.held || up.until > now);
        toasts.up.iter().rev().map(|up| (up.number, up.error, up.words.clone(), up.action.clone(), up.place, up.until, up.held)).collect::<Vec<_>>()
    });
    for (number, error, words, action, place, until, held) in shown {
        let of = place.and_then(|place| rect_by_id(place.of)).filter(|r| r.w >= 200.0 && r.h > 0.0).unwrap_or(Rect { x: 0.0, y: 0.0, w: window.0, h: window.1 });
        let foot = place.and_then(|place| place.above).and_then(rect_by_id).map_or(of.y + of.h, |above| above.y);
        let at = match feet.iter_mut().find(|(known, _)| *known == place) {
            Some((_, y)) => y,
            None => {
                feet.push((place, foot.min(window.1) - FOOT));
                &mut feet.last_mut().expect("just pushed").1
            }
        };
        let size = rect_of(toast_key(number));
        let (w, h) = size.map_or((0.0, 0.0), |r| (r.w, r.h));
        let (x, y) = ((of.x + (of.w - w) * 0.5).round(), (*at - h).max(FOOT).round());
        *at = y - GAP;
        let button = action.map(|(label, run)| {
            subtle_button(label).key(("toast-action", number)).h(24.0).px(8.0).shrink0().on_click(move |app: &mut A| {
                dismiss(number);
                run(app);
            })
        });
        let line = row()
            .key(toast_key(number))
            .max_w(WIDTH.min(of.w - 2.0 * FOOT))
            .items_start()
            .gap(8.0)
            .pl(12.0)
            .pr(6.0)
            .py(7.0)
            .radius(10.0)
            .bg(t.flyout)
            .border(t.flyout_stroke)
            .role(if error { Role::Alert } else { Role::Status })
            .aria_label(words.clone())
            // (a press on it is for its words)
            .on_click(|_| {})
            .cursor(CursorKind::Default)
            .on_hover_change(move |_, over| {
                with(|toasts| {
                    if let Some(up) = toasts.up.iter_mut().find(|up| up.number == number) {
                        up.held = over;
                        // Left, it goes soon, but not under the pointer's heels.
                        up.until = up.until.max(Instant::now() + Duration::from_millis(1500));
                    }
                });
                repaint();
            })
            .child(error.then(|| icon("CircleAlert", 14.0).color(t.critical).shrink0().mt(4.0)))
            .child(col().min_w(0.0).max_h(160.0).clip().py(3.0).child(text(words).ty(CAPTION).color(t.text_primary).selectable()))
            .child(button)
            .child(icon_button("X", close.to_owned()).key(("toast-close", number)).size(22.0, 22.0).radius(5.0).shrink0().on_click(move |_| dismiss(number)))
            .child(custom(move |_: &mut A, ui, _| {
                if !held {
                    ui.wake_after((until - Instant::now()).as_secs_f32().max(0.0) + 0.02);
                }
            }).size(0.0, 0.0).pass_through())
            .overlay_at(x, y);
        // Hidden for the first frame, while it is measured.
        if size.is_none() {
            repaint();
            all = all.child(line.opacity(0.0));
        } else {
            all = all.child(line);
        }
    }
    all
}
