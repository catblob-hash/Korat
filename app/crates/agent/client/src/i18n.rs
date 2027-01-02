//! The interface's texts, each written in Chinese and English where it is used: `t("保存", "Save")`. The language in use is
//! the whole app's (`korat_lang`), and a third one has its words for these in its file.

pub use korat_lang::{Lang, current, locale, set, system, t, tf};
