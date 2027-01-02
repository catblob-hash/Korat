//! The model layer: one model step per frame of NDJSON, in process. It carries the Vercel AI SDK's wire behaviour for
//! every family itself. See [`service::Sidecar`] for the boundary.
//!
//! Layers, top down, with what each was in the SDK:
//!
//! - [`service`], [`step`]: `main.ts`.
//! - [`stream_text`], [`prompt`]: the `ai` package's `streamText` and prompt conversion.
//! - [`providers`]: `providers.ts` and each `@ai-sdk/*` language model.
//! - [`dialect`]: the sidecar's `fetch` wrappers per endpoint family.
//! - [`http`], [`sse`], [`api`]: `fetch`, the event-stream parser, `postJsonToApi`.


pub mod json;
pub mod api;
pub mod async_tools;
pub mod claude_agent;
pub mod dialect;
pub mod error;
pub mod http;
pub mod model;
pub mod prompt;
pub mod protocol;
pub mod providers;
pub mod reasoning;
pub mod search;
pub mod service;
pub mod sse;
pub mod step;
pub mod stream_text;
pub mod system_append;
pub mod tool_append;

pub use protocol::{MAX_LINE_BYTES, PROTOCOL_VERSION};
pub use service::Sidecar;
