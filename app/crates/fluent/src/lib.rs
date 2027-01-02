//! A small, fast Fluent Design toolkit: instanced GPU rendering, incremental text and immediate-mode widgets.

#[cfg(any(target_os = "macos", target_os = "ios"))]
mod coretext;
pub mod edit;
pub mod el;
pub mod gpu;
pub mod keys;
pub mod lucide;
pub mod md;
mod occlusion;
pub mod spell;
mod svg;
pub mod text;
pub mod theme;
pub mod ui;
mod wheel;

pub use edit::TextEdit;
pub use gpu::{blur_into, queue_image, queue_live_image, queue_target_image, release_image, write_image, ImageId, PlatePass, Renderer, Scene};
#[cfg(not(target_family = "wasm"))]
pub use gpu::Gpu;
#[cfg(target_os = "macos")]
pub use gpu::{queue_surface_image, show_surface, SurfaceFrame};
pub use svg::{svg_image, svg_size};
pub use text::{BlockKind, Doc, TextCtx};
pub use theme::{Color, Theme, TypeStyle, Weight};
pub use wheel::WheelAxis;
pub use ui::{rect, reduced_motion, set_reduced_motion, CursorKind, Icon, Input, Key, KeyPress, MenuItem, Rect, Scroll, Severity, Ui, UiMemory};
