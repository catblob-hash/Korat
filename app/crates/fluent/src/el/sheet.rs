//! A dialog, as every one is laid out: its name with its tools at the end (the last one closes it), what it asks in rows
//! with their names in a column of their own, its buttons at the foot.

use std::rc::Rc;
use std::sync::Arc;

use super::*;
use crate::theme::{BODY_SMALL, BODY_STRONG};

/// A dialog's corners.
pub const SHEET_CORNER: f32 = 14.0;
/// The room at its sides.
pub const SHEET_X: f32 = 20.0;
/// The column its rows' names are in.
pub const SHEET_NAME_W: f32 = 88.0;
const ROW_H: f32 = 32.0;

/// The dialog surface, centred over the window with what is behind it dimmed. `on_backdrop` runs on a press outside it.
pub fn dialog<A: 'static>(width: f32, body: El<A>, on_backdrop: Option<Handler<A>>) -> El<A> {
    dialog_of(width, 0.0, body, on_backdrop)
}

/// [`dialog`], at least `height` high.
fn dialog_of<A: 'static>(width: f32, height: f32, body: El<A>, on_backdrop: Option<Handler<A>>) -> El<A> {
    let t = theme();
    let backdrop = on_backdrop.clone();
    let (window_w, window_h) = window_size();
    row()
        .center()
        .bg(t.scrim)
        .when(backdrop.is_some(), move |e| {
            let f = backdrop.expect("checked");
            e.on_click(move |a| f(a))
        })
        .child(
            div()
                .w(width.min(window_w - 32.0))
                .min_h(height)
                .max_h((window_h - 48.0).max(120.0))
                .bg(t.flyout)
                .when(t.scrim.a == 0, |e| e.border(t.flyout_stroke))
                .radius(SHEET_CORNER)
                .clip()
                .eases_height()
                // Clicks on the box stay on the box.
                .on_click(|_| {})
                .role(Role::GenericContainer)
                .cursor(CursorKind::Default)
                // (as high as the box on its way from one height to another as well: what is at its foot stays there)
                .child(body.grow().min_h(0.0)),
        )
        .modal_layer(on_backdrop)
}

/// A dialog's first row: what it is, what it is about, its tools.
pub fn sheet_head<A: 'static>(title: impl Into<Arc<str>>, about: impl Into<Arc<str>>, tools: Vec<El<A>>) -> El<A> {
    let t = theme();
    let about: Arc<str> = about.into();
    let name = text(title).ty(BODY_STRONG).color(t.text_primary).role(Role::Heading).aria_level(2);
    let mut head = row().w_full().min_h(52.0).py(10.0).pl(SHEET_X).pr(12.0).gap(10.0).items_center().shrink0();
    head = if about.is_empty() { head.child(name.flex1().min_w(0.0)) } else { head.child(name.nowrap()).child(text(about).ty(BODY_SMALL).color(t.text_tertiary).ellipsis().flex1().min_w(0.0)) };
    head.children(tools)
}

/// A row of a dialog: its name, what sets it.
pub fn sheet_item<A: 'static>(name: impl Into<Arc<str>>, control: El<A>) -> El<A> {
    let name = row().w(SHEET_NAME_W).min_h(ROW_H).items_center().shrink0().child(text(name).ty(BODY_SMALL).color(theme().text_secondary));
    row().w_full().gap(12.0).items_start().child(name).child(col().flex1().min_w(0.0).min_h(ROW_H).justify_center().child(control))
}

/// A hairline across a dialog, between two parts of it.
pub fn sheet_line<A: 'static>() -> El<A> {
    div().w_full().h(1.0).shrink0().border_top_faded(theme().divider)
}

/// What is said under a dialog's rows, in line with what sets them.
pub fn sheet_under<A: 'static>(e: El<A>) -> El<A> {
    row().w_full().pl(SHEET_NAME_W + 12.0).child(e)
}

/// What a dialog that only asks says.
pub fn sheet_words<A: 'static>(words: impl Into<Arc<str>>) -> El<A> {
    text(words).ty(BODY_SMALL).color(theme().text_secondary)
}

/// A dialog being put together.
pub struct Sheet<A: 'static> {
    key: u64,
    width: f32,
    title: Arc<str>,
    about: Arc<str>,
    tools: Vec<El<A>>,
    body: Vec<El<A>>,
    /// Buttons at the foot's start, and at its end.
    start: Vec<El<A>>,
    foot: Vec<El<A>>,
    close_words: Arc<str>,
    close: Handler<A>,
    /// A press outside it and Escape close it.
    leaves: bool,
    filled: Option<f32>,
    steady: f32,
}

impl<A: 'static> Sheet<A> {
    /// The key of the button that closes the one of this key is [`Sheet::close_key`].
    pub fn new(key: impl Hash, width: f32, title: impl Into<Arc<str>>, close_words: impl Into<Arc<str>>, close: impl Fn(&mut A) + 'static) -> Self {
        Self { key: hash_key(key), width, title: title.into(), about: "".into(), tools: Vec::new(), body: Vec::new(), start: Vec::new(), foot: Vec::new(), close_words: close_words.into(), close: Rc::new(close), leaves: true, filled: None, steady: 0.0 }
    }

    pub fn close_key(key: impl Hash) -> (&'static str, u64) {
        ("sheet-close", hash_key(key))
    }

    /// The key of what scrolls in it.
    pub fn body_key(key: impl Hash) -> (&'static str, u64) {
        ("sheet-body", hash_key(key))
    }

    /// What it is about, after its name.
    pub fn about(mut self, about: impl Into<Arc<str>>) -> Self {
        self.about = about.into();
        self
    }

    pub fn tool(mut self, tool: El<A>) -> Self {
        self.tools.push(tool);
        self
    }

    /// One more of what is in it, 10 under the last.
    pub fn child(mut self, e: impl IntoIterator<Item = El<A>>) -> Self {
        self.body.extend(e);
        self
    }

    pub fn foot(mut self, buttons: Vec<El<A>>) -> Self {
        self.foot = buttons;
        self
    }

    /// Buttons at the other end of the foot (one that deletes).
    pub fn foot_start(mut self, buttons: impl IntoIterator<Item = El<A>>) -> Self {
        self.start.extend(buttons);
        self
    }

    /// Whether a press outside it and Escape close it too (unless told: they do).
    pub fn leaves(mut self, on: bool) -> Self {
        self.leaves = on;
        self
    }

    /// As tall as this, whatever is in it: that reaches the dialog's edges, under a line across it, and does its own scrolling.
    pub fn filled(mut self, height: f32) -> Self {
        self.filled = Some(height);
        self
    }

    /// At least as tall as this: the room for what comes later (an answer from another machine, a list, an error), so that the dialog
    /// stays as it is when it does. With more in it than that it gets higher.
    pub fn steady(mut self, height: f32) -> Self {
        self.steady = height;
        self
    }

    pub fn build(self) -> El<A> {
        let Self { key, width, title, about, mut tools, body, start, foot, close_words, close, leaves, filled, steady } = self;
        let leave = close.clone();
        tools.push(icon_button("X", close_words).key(("sheet-close", key)).on_click(move |a: &mut A| leave(a)));
        let room = (window_size().1 - 48.0).clamp(120.0, 760.0);
        let inner = col().key(("sheet", key)).child(sheet_head(title.clone(), about, tools));
        let mut inner = match filled {
            Some(height) => inner.h(height.min(room)).child(col().key(("sheet-body", key)).w_full().flex1().min_h(0.0).border_top(theme().divider).children(body)),
            None => inner.max_h(room).child(col().key(("sheet-body", key)).w_full().min_h(0.0).grow().scroll_y().px(SHEET_X).pt(4.0).pb(if foot.is_empty() { 20.0 } else { 0.0 }).gap(10.0).children(body)),
        };
        if !foot.is_empty() || !start.is_empty() {
            let one = |b: El<A>| b.h(ROW_H).px(16.0);
            inner = inner.child(row().w_full().px(SHEET_X).py(18.0).gap(8.0).items_center().shrink0().children(start).child(div().flex1()).children(foot.into_iter().map(one)));
        }
        dialog_of(width, steady.min(room), inner, leaves.then_some(close)).aria_label(title)
    }
}
