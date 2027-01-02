//! The shapes other areas own that a task row is made from: the browser pane's and the terminal pane's own.

pub use agent_pane_browser::browser::BrowserStatus;
pub use agent_pane_browser::preview::{preview_page_is_served_by, preview_server_address, PreviewServerSnapshot, PreviewServerStatus};
pub use agent_pane_terminal::{TerminalPhase, TerminalSessionState};
