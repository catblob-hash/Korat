//! The system's file dialogs, and its clipboard. In a browser they are the page's: what is picked there is uploaded first (its path is where
//! it went, `web::upload`), and what is saved goes to a folder whose files the browser downloads (`web::downloads`). They wait for
//! the user: on a thread of their own.

#[cfg(feature = "desktop")]
pub use rfd::FileDialog;

/// No dialogs: a program with no window. In a page: the browser's.
#[cfg(not(feature = "desktop"))]
#[derive(Default)]
pub struct FileDialog {
    #[cfg_attr(not(target_family = "wasm"), allow(dead_code))]
    endings: Vec<String>,
    name: String,
}

#[cfg(not(feature = "desktop"))]
impl FileDialog {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_filter(mut self, _: &str, endings: &[&str]) -> Self {
        self.endings.extend(endings.iter().map(|e| (*e).to_owned()));
        self
    }

    pub fn set_file_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    pub fn set_directory(self, _: impl AsRef<std::path::Path>) -> Self {
        self
    }

    pub fn pick_folder(self) -> Option<std::path::PathBuf> {
        None
    }

    pub fn pick_file(self) -> Option<std::path::PathBuf> {
        #[cfg(target_family = "wasm")]
        return crate::web::pick(&self.endings, false)?.into_iter().next();
        #[cfg(not(target_family = "wasm"))]
        None
    }

    pub fn pick_files(self) -> Option<Vec<std::path::PathBuf>> {
        #[cfg(target_family = "wasm")]
        return crate::web::pick(&self.endings, true);
        #[cfg(not(target_family = "wasm"))]
        None
    }

    /// Where to write it.
    pub fn save_file(self) -> Option<std::path::PathBuf> {
        #[cfg(target_family = "wasm")]
        return crate::web::download_as(&self.name);
        #[cfg(not(target_family = "wasm"))]
        None
    }
}

// ---------------------------------------------------------------- the clipboard

/// What is on the clipboard: a text, or a picture as a PNG.
#[derive(Default)]
pub struct Clip {
    pub text: Option<String>,
    pub png: Option<Vec<u8>>,
}

#[cfg(feature = "desktop")]
pub fn clip() -> Clip {
    let mut c = arboard::Clipboard::new().ok();
    let text = c.as_mut().and_then(|c| c.get_text().ok());
    let png = c.as_mut().and_then(|c| c.get_image().ok()).map(|img| crate::imgops::png_rgba(img.width as u32, img.height as u32, &img.bytes));
    Clip { text, png }
}

#[cfg(feature = "desktop")]
pub fn put_text(text: String) {
    if let Ok(mut c) = arboard::Clipboard::new() {
        let _ = c.set_text(text);
    }
}

/// A picture (in any format there is a reader for) onto the clipboard.
#[cfg(feature = "desktop")]
pub fn put_image(bytes: &[u8]) {
    if let Some((rgba, w, h)) = crate::pics::rgba(bytes)
        && let Ok(mut c) = arboard::Clipboard::new()
    {
        let _ = c.set_image(arboard::ImageData { width: w as usize, height: h as usize, bytes: std::borrow::Cow::Owned(rgba) });
    }
}

#[cfg(target_family = "wasm")]
pub use crate::web::{clip, put_image, put_text};

#[cfg(not(any(feature = "desktop", target_family = "wasm")))]
pub fn clip() -> Clip {
    Clip::default()
}

#[cfg(feature = "phone")]
pub fn put_text(text: String) {
    crate::phone::say(serde_json::json!({"copy": text}));
}

#[cfg(not(any(feature = "desktop", target_family = "wasm", feature = "phone")))]
pub fn put_text(_: String) {}

#[cfg(not(any(feature = "desktop", target_family = "wasm")))]
pub fn put_image(_: &[u8]) {}
