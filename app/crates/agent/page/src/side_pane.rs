//! One page of the side panel: what it is called, and what it holds. The panel draws the page's own row and its controls
//! (see `side_panel`), and `strip` its tab.

use agent_client::prelude::*;
use agent_ui_common::side_column::{HEAD_PAD, HEAD_ROW};

use crate::menu::MenuSection;

pub struct SidePane {
    pub id: String,
    /// The page's name, for a screen reader: what is seen of it is its tab, and nothing on the page repeats that.
    pub title: String,
    /// The page's first row, for controls it has more of than fit the panel's bar: the browser's address and buttons.
    pub header: Option<E>,
    /// Controls the page puts in the panel's own bar while it is on show, before its menu.
    pub trailing: Option<E>,
    /// The page's own menu rows. Given any, the panel's bar grows a `⋮` for them while the page is on show.
    pub menu_sections: Vec<MenuSection>,
    pub body: E,
}

impl SidePane {
    pub fn new(id: impl Into<String>, title: impl Into<String>, body: E) -> Self {
        Self { id: id.into(), title: title.into(), header: None, trailing: None, menu_sections: Vec::new(), body }
    }
}

/// The body's key, for whatever needs its rectangle.
pub fn side_pane_body_key(id: &str) -> u64 {
    hash_key(("side-pane-body", id))
}

/// The page: its own row over its body, filling the panel under the bar.
pub fn side_pane_page(id: &str, title: &str, header: Option<E>, body: E) -> E {
    let mut page: E = col().key(("side-pane", id)).role(Role::TabPanel).aria_label(title).w_full().h_full().min_w(0.0).min_h(0.0);
    if let Some(header) = header {
        page = page.child(row().key(("side-pane-header", id)).h(HEAD_ROW).shrink0().px(HEAD_PAD).items_center().gap(6.0).min_w(0.0).child(row().flex1().min_w(0.0).items_center().child(header)));
    }
    page.child(col().key(side_pane_body_key(id)).flex1().min_w(0.0).min_h(0.0).clip().child(body))
}
