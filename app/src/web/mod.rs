//! Korat in a browser (`docs/web.md`). One program, `korat-web`, in two halves made of the app's own code:
//!
//! - the page ([`shell`]): the app itself, compiled for the browser. It has the canvas, the pages and the settings. Its disk is the
//!   server's ([`disk`]), and what it asks of other addresses goes by way of the server ([`relay`]).
//! - the server ([`serve`]), on the machine with the GPU: it gives the page out, keeps its files, and runs its workflows ([`host`]: the
//!   app without a window), so that they go on with no page open.

#[cfg(not(target_family = "wasm"))]
pub mod host;
#[cfg(not(target_family = "wasm"))]
pub mod serve;

#[cfg(target_family = "wasm")]
pub mod disk;
#[cfg(target_family = "wasm")]
mod page;
#[cfg(target_family = "wasm")]
pub mod relay;
#[cfg(target_family = "wasm")]
pub mod shell;
#[cfg(target_family = "wasm")]
pub mod wire;

#[cfg(target_family = "wasm")]
pub use page::*;
