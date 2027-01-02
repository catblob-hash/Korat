//! No Agent: `korat-web`, the page and the program that serves it. What the rest of the app asks of `agent.rs`, with nothing behind it.

use std::sync::Arc;
use std::time::Instant;

use crate::app::App;

type E = fluent::el::El<App>;

#[derive(Default)]
pub struct Agent {
    pub quiet_wake: Option<Arc<dyn Fn() + Send + Sync>>,
}

pub fn await_page(_: &mut App, _: Instant) -> bool {
    false
}

pub fn tick(_: &mut App) -> bool {
    false
}

pub fn shown(_: &mut App, _: bool) {}

pub fn theme(app: &App) -> fluent::Theme {
    app.theme()
}

pub fn light(_: &mut App) -> Option<fluent::Color> {
    None
}

pub fn page(_: &mut App, _: (f32, f32)) -> E {
    fluent::el::div()
}
