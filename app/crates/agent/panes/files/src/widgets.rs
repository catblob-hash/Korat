//! Small pieces several of this crate's views share: upstream's `IconButton` and a spinner. Menus, `PathText` and Markdown are
//! `agent_ui_common`'s, and the pane's frame is the shell's `side_pane`.

use agent_client::prelude::*;

/// `IconButton` at a given box size. `name` is the Lucide name upstream imports.
pub fn tool(key: impl std::hash::Hash, name: &'static str, tip: impl Into<Arc<str>>, side: f32, glyph: f32) -> E {
    let t_ = theme();
    row().key(key).center().size(side, side).shrink0().radius(5.0).hover_bg(t_.subtle_hover).press_bg(t_.subtle_pressed).tooltip(tip).child(icon(name, glyph).color(t_.text_secondary))
}

/// The same, shown pressed: `aria-pressed`.
pub fn tool_pressed(button: E, pressed: bool) -> E {
    let button = button.aria_pressed(pressed);
    if pressed { button.bg(theme().subtle_pressed) } else { button }
}

/// A turning `LoaderCircle`, which asks for its own frames.
pub fn spinner(size: f32) -> E {
    icon("LoaderCircle", size).color(theme().text_tertiary).spinning().pass_through()
}

pub type Action = Rc<dyn Fn(&mut App)>;
