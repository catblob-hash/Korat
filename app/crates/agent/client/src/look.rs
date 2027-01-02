//! What the pages here need of the app's look besides the toolkit's theme: the theme and the language as chosen, which the
//! Appearance page sets for the whole app, and what lies under code by day and by night.

use std::cell::Cell;

use fluent::Color;

use crate::i18n::Lang;
use crate::model::ThemePreference;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Look {
    pub theme: ThemePreference,
    /// `None`: the system's.
    pub language: Option<Lang>,
    /// Under code, by day and by night: a sample of either is seen whichever is on.
    pub code: [Color; 2],
}

const PLAIN: Look = Look { theme: ThemePreference::System, language: None, code: [Color::WHITE, Color::BLACK] };

thread_local! {
    static LOOK: Cell<Look> = const { Cell::new(PLAIN) };
    static CHOSEN: Cell<Option<Look>> = const { Cell::new(None) };
}

/// The app's look now, before the views are built.
pub fn set(look: Look) {
    LOOK.with(|cell| cell.set(look));
}

pub fn get() -> Look {
    LOOK.with(Cell::get)
}

/// The Appearance page chose another theme or language: it shows at once, and the app keeps it.
pub fn choose(look: Look) {
    set(look);
    CHOSEN.with(|cell| cell.set(Some(look)));
    fluent::el::repaint();
}

/// What was chosen since this was last asked.
pub fn take_chosen() -> Option<Look> {
    CHOSEN.with(Cell::take)
}
