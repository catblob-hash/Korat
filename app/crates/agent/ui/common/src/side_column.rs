//! The list beside what a page of the side panel shows: the folders of a page of files, the files of a review.

use agent_client::prelude::*;

/// The height of a page's first row, which the toggle is in.
pub const HEAD_ROW: f32 = 34.0;
/// What that row keeps from the page's edges, and so where the toggle stands.
pub const HEAD_PAD: f32 = 6.0;

/// Shows the list or puts it away: the first thing in the page's first row, the same on every page, whether the list is there or not.
/// A page with no room for the list beside what it shows has no toggle either.
pub fn column_toggle(key: impl std::hash::Hash, visible: bool, label: &'static str, on_click: Handler<App>) -> E {
    let t_ = theme();
    row().key(key).center().size(24.0, 24.0).radius(5.0).shrink0().tooltip(label).aria_pressed(visible).child(icon("PanelLeft", 14.0).color(if visible { t_.text_primary } else { t_.text_secondary })).when(visible, |e| e.bg(t_.subtle_pressed)).hover_bg(t_.subtle_hover).on_click(move |app: &mut App| on_click(app))
}
