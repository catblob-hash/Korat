//! Korat's list: where a plugin's requests and links can lead without its user being asked. Everything else a plugin names is shown to its user
//! first, each time the instance is opened.
//!
//! What an entry has to be, for anyone who adds one:
//! - The site is not the plugin's author's, and nobody but the site itself can find out what was asked: no counts of what was looked at or fetched
//!   that others can read (which leaves out Wikimedia, whose are published every day), nothing that shows a search to somebody else.
//! - A `GET` changes nothing there. Only `GET` is let through to an entry.
//! - Of a site with more than that, the entry is the part that is so, and no more.

use crate::pure::{address, beneath};

/// Addresses requests can go beneath.
const SITES: [&str; 3] = [
    // The Metropolitan Museum of Art: its Open Access API, and the pictures it names
    "https://collectionapi.metmuseum.org/public/collection/",
    "https://images.metmuseum.org/CRDImages/",
    "https://images2.metmuseum.org/CRDImages/",
];

/// Whether requests beneath `base` stay beneath one of the list's.
pub fn site(base: &str) -> bool {
    SITES.iter().any(|s| *s == base || beneath(s, base))
}

/// Korat's own site, which its nodes link to.
const OWN: &str = "https://getkorat.com/";

/// Whether a link leads to a page of the list: Korat's own, or a folder or a file of a project on GitHub, where the author writes the text, not the page. (Two names
/// alone are not enough: `github.com/login/device` is the page that lets another device into one's account.)
pub fn page(url: &str) -> bool {
    if beneath(OWN, url) && !url.contains('?') {
        return true;
    }
    let Some(path) = address(url).filter(|h| *h == "github.com").and_then(|_| url.strip_prefix("https://github.com/")) else { return false };
    let parts: Vec<&str> = path.split('/').collect();
    beneath("https://github.com/", url) && !path.contains('?') && parts.len() >= 4 && matches!(parts[2], "tree" | "blob")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pure;

    #[test]
    fn the_list_is_of_bases() {
        for s in SITES {
            assert!(pure::base(s) && s.ends_with('/') && site(s), "{s}");
        }
        assert!(site("https://collectionapi.metmuseum.org/public/collection/v1.1/search"));
        for no in ["https://collectionapi.metmuseum.org/", "https://collectionapi.metmuseum.org/public/collection/../x", "https://images.metmuseum.org.evil.com/CRDImages/", "https://evil.com/", ""] {
            assert!(!site(no), "{no}");
        }
        assert!(page("https://github.com/korat-org/Korat/tree/main/plugins/examples/film-grain") && page("https://github.com/a/b/blob/main/README.md"));
        assert!(page("https://getkorat.com/docs/llm-options"));
        for no in ["https://getkorat.com.evil.com/docs", "http://getkorat.com/docs", "https://x.getkorat.com/docs", "https://getkorat.com/go?to=https://evil.com", "https://github.com/login/device", "https://github.com/a/b", "https://github.com/a/b/releases/download/v1/x.exe", "https://github.com/a/b/raw/main/x.dmg", "https://github.com/a/tree/main", "https://github.com/a/b/tree/../../../login/device",
            "https://github.com/a/b/blob/main/x?raw=true", "https://gist.github.com/a/b/tree/x", "https://github.com.evil.com/a/b/tree/x", "https://evil.com/a/b/tree/main"] {
            assert!(!page(no), "{no}");
        }
    }
}
