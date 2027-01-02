//! The app's window, which the host asks for when something needs the user.

use std::sync::{Arc, RwLock};

type Show = Arc<dyn Fn() + Send + Sync>;

static SHOW: RwLock<Option<Show>> = RwLock::new(None);

pub(crate) fn set_show(show: Option<Show>) {
    *SHOW.write().unwrap_or_else(|p| p.into_inner()) = show;
}

pub(crate) fn show() {
    if let Some(show) = SHOW.read().unwrap_or_else(|p| p.into_inner()).clone() {
        show();
    }
}
