//! Getting a page to an address: the sequential parts of upstream's `BrowserPanel.tsx`. They run on a task
//! thread, and take the host as a trait so the order can be tested against a script.

use crate::address::normalize_browser_address;
use crate::browser::BrowserStatus;
use crate::preview::preview_addresses_match;

/// The host, as far as one page's flows reach it.
pub trait PageOps {
    fn status(&self) -> Result<BrowserStatus, String>;
    fn navigate(&self, url: &str) -> Result<BrowserStatus, String>;
    /// `onOpenPage`: opens this tab's page the way selecting the tab does.
    fn open_page(&self, url: &str) -> Result<(), String>;
}

/// One page's flows.
pub struct PageFlow<'a, O: PageOps> {
    pub ops: &'a O,
    /// What the pane last heard of the page.
    pub has_page: bool,
    pub suspended: bool,
}

impl<O: PageOps> PageFlow<'_, O> {
    /// The address bar and a server row. A tab with no page gets one *at the address it is going to*.
    pub fn navigate(&self, raw: &str) -> Result<BrowserStatus, String> {
        let url = normalize_browser_address(raw)?;
        if self.has_page || self.suspended {
            return self.ops.navigate(&url);
        }
        self.ops.open_page(&url)?;
        // An open that failed says why only in the status it leaves behind.
        let opened = self.ops.status()?;
        if !opened.has_page || opened.suspended {
            return Err(opened.error.clone().unwrap_or_else(|| agent_client::t("无法打开这个标签页的页面", "Could not open this tab's page").to_owned()));
        }
        if preview_addresses_match(&opened.url, &url) {
            return Ok(opened);
        }
        self.ops.navigate(&url)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[derive(Default)]
    struct Script {
        calls: RefCell<Vec<String>>,
        status: RefCell<BrowserStatus>,
        open_leaves_error: Option<String>,
    }

    impl PageOps for Script {
        fn status(&self) -> Result<BrowserStatus, String> {
            self.calls.borrow_mut().push("status".into());
            Ok(self.status.borrow().clone())
        }
        fn navigate(&self, url: &str) -> Result<BrowserStatus, String> {
            self.calls.borrow_mut().push(format!("navigate {url}"));
            let mut status = self.status.borrow_mut();
            status.url = url.to_owned();
            Ok(status.clone())
        }
        fn open_page(&self, url: &str) -> Result<(), String> {
            self.calls.borrow_mut().push(format!("open {url}"));
            let mut status = self.status.borrow_mut();
            if let Some(error) = &self.open_leaves_error {
                status.error = Some(error.clone());
                return Ok(());
            }
            status.has_page = true;
            status.url = url.to_owned();
            Ok(())
        }
    }

    fn flow(script: &Script) -> PageFlow<'_, Script> {
        let status = script.status.borrow();
        PageFlow { ops: script, has_page: status.has_page, suspended: status.suspended }
    }

    #[test]
    fn a_live_page_navigates() {
        let script = Script::default();
        *script.status.borrow_mut() = BrowserStatus { has_page: true, open: true, url: "http://localhost:5173/".into(), ..Default::default() };
        assert_eq!(flow(&script).navigate("http://localhost:3000/").unwrap().url, "http://localhost:3000/");
        assert_eq!(*script.calls.borrow(), ["navigate http://localhost:3000/"]);
    }

    #[test]
    fn a_tab_with_no_page_gets_one_at_the_address() {
        let script = Script::default();
        assert!(flow(&script).navigate("http://localhost:3000/").unwrap().has_page);
        assert_eq!(*script.calls.borrow(), ["open http://localhost:3000/", "status"]);
    }

    #[test]
    fn a_tab_that_cant_get_a_page_says_why() {
        let script = Script { open_leaves_error: Some("no window".into()), ..Default::default() };
        assert_eq!(flow(&script).navigate("http://localhost:3000/").unwrap_err(), "no window");
    }
}
