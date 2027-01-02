//! The dialogs of the page: fluent's [`Sheet`], its way out named in the interface's language.

use std::hash::Hash;

use agent_client::prelude::*;

/// A dialog that is being put together.
pub fn sheet(key: impl Hash, width: f32, title: impl Into<Arc<str>>, close: impl Fn(&mut App) + 'static) -> Sheet<App> {
    let title = title.into();
    let words = tf("关闭 {title}", "Close {title}", &[("title", &title)]);
    Sheet::new(key, width, title, words, close)
}
