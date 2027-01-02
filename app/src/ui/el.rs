//! fluent's elements with their words in the interface's language (i18n): the views take these in place of
//! fluent::el's own. `raw_text` shows a text as it is (a file name, a prompt, what a model wrote).

pub use fluent::el::*;

use std::sync::Arc;

use crate::i18n::tr_arc;

pub use crate::brand::CORNER;

pub fn text<A>(s: impl Into<Arc<str>>) -> El<A> {
    fluent::el::text(tr_arc(s.into()))
}

/// A failure, floating over the page for a few seconds: nothing of the page moves for it.
pub fn toast_error(words: impl Into<Arc<str>>) {
    fluent::el::toast_error(tr_arc(words.into()));
}

/// The same for something that went well, or is only good to know.
pub fn toast_note(words: impl Into<Arc<str>>) {
    fluent::el::toast_note(tr_arc(words.into()));
}

/// A failure the page's state holds, said as it appears (told every frame, with nothing while there is none).
pub fn toast_while(key: impl std::hash::Hash, words: Option<&str>) {
    fluent::el::toast_while(key, words.map(|w| tr_arc(w.into())).as_deref());
}

/// A text as it is, never translated.
pub fn raw_text<A>(s: impl Into<Arc<str>>) -> El<A> {
    fluent::el::text(s)
}

pub fn button<A>(label: impl Into<Arc<str>>) -> El<A> {
    fluent::el::button(tr_arc(label.into()))
}

pub fn accent_button<A>(label: impl Into<Arc<str>>) -> El<A> {
    fluent::el::accent_button(tr_arc(label.into()))
}

pub fn subtle_button<A>(label: impl Into<Arc<str>>) -> El<A> {
    fluent::el::subtle_button(tr_arc(label.into()))
}

pub fn danger_button<A>(label: impl Into<Arc<str>>) -> El<A> {
    fluent::el::danger_button(tr_arc(label.into()))
}

pub fn menu_row<A: 'static>(label: impl Into<Arc<str>>, on_select: impl Fn(&mut A) + 'static) -> MenuRow<A> {
    MenuRow::new(tr_arc(label.into()), on_select)
}

/// A tooltip in the interface's language.
pub trait Tip {
    fn tip(self, t: impl Into<Arc<str>>) -> Self;
}

impl<A> Tip for El<A> {
    fn tip(self, t: impl Into<Arc<str>>) -> Self {
        self.tooltip(tr_arc(t.into()))
    }
}

/// A field's placeholder in the interface's language.
pub trait Ph {
    fn ph(self, p: impl Into<Arc<str>>) -> Self;
}

impl<A: 'static> Ph for Field<A> {
    fn ph(self, p: impl Into<Arc<str>>) -> Self {
        self.placeholder(tr_arc(p.into()))
    }
}
