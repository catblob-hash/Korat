//! `<LoaderCircle className="spin" />`.

use agent_client::prelude::*;

/// Asks for frames only while it is painted, so a hidden spinner costs nothing.
pub fn spinner(size: f32, color: Option<Color>) -> E {
    let spinner: E = icon("LoaderCircle", size).spinning();
    match color {
        Some(c) => spinner.color(c),
        None => spinner,
    }
}
