//! The conversations pinned to the top of the list, whichever project each is in: a view preference, in the order the user gave them.

use crate::workspaces::reorder_items;
use crate::App;

const PINNED_KEY: &str = "korat.pinned-conversations";

impl App {
    /// The pinned conversations' ids, in their order.
    pub fn pinned_conversations(&mut self) -> Vec<String> {
        self.ui_store().get_json(PINNED_KEY).unwrap_or_default()
    }

    /// Pins a conversation, after those already pinned, or gives it back to its project.
    pub fn pin_conversation(&mut self, conversation_id: &str, pinned: bool) {
        self.change_pins(|ids| {
            ids.retain(|id| id != conversation_id);
            if pinned {
                ids.push(conversation_id.to_owned());
            }
        });
    }

    /// Puts a pinned conversation next to another one.
    pub fn reorder_pinned_conversation(&mut self, conversation_id: &str, target_id: &str, after: bool) {
        self.change_pins(|ids| {
            reorder_items(ids, conversation_id, target_id, after, String::as_str);
        });
    }

    /// (nothing is written when nothing changed: this also runs for every conversation deleted)
    fn change_pins(&mut self, change: impl FnOnce(&mut Vec<String>)) {
        let before = self.pinned_conversations();
        let mut after = before.clone();
        change(&mut after);
        if after != before {
            self.ui_store_update(|store| store.set_json(PINNED_KEY, &after));
            crate::prelude::repaint();
        }
    }
}
