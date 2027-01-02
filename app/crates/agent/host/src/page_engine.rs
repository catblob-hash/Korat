//! The page engine on macOS: the system's `WKWebView`, which lives in the shim (`tauri::webview`).

use tauri::{webview, Position, Size};

pub(crate) use tauri::webview::{DialogDecision, PageDialog, Webview as PageView, WebviewBuilder};
pub(crate) type PageBuilder = WebviewBuilder<tauri::Wry>;

/// The page with this label, if it is alive. Every page is registered process-wide, so no handle is needed.
pub(crate) fn get(label: &str) -> Option<PageView> {
    webview::live_page(label)
}

pub(crate) fn add_child(window: &tauri::Window, builder: PageBuilder, position: impl Into<Position>, size: impl Into<Size>) -> Result<PageView, String> {
    window.add_child(builder, position, size)
}
