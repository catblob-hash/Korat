//! The Agent's page: what is drawn on it, the components no other crate here owns, and the wiring between surfaces.
//! [`root::page`] is what the app draws, and [`page`] is what it does with it.

pub mod actions;
pub mod chat;
pub mod composer;
pub mod dialogs;
pub mod effects;
pub mod launcher;
pub mod menu;
pub mod offers;
pub mod page;
pub mod panes;
pub mod root;
pub mod scenes;
pub mod shortcuts;
pub mod side_pane;
pub mod side_panel;
pub mod sidebar;
pub mod state;
pub mod strip;
pub mod topbar;
pub mod widgets;
