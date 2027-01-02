//! Who may ask, where no key says so: a web page can send a request to any address its reader's machine can reach, this one's included. What a browser sends
//! says which page it is of (`Origin`); programs send no such thing. So without a key a page of another site is refused, as serving.md promises, and on the
//! local interface every name but this machine's own: a site can make its name mean 127.0.0.1 once its page is there (DNS rebinding), and then reads the answers.

use axum::http::{header, HeaderMap};
use std::net::IpAddr;

/// The host of "host", "host:port", "[v6]:port".
fn host(at: &str) -> &str {
    match at.strip_prefix('[') {
        Some(v6) => v6.split(']').next().unwrap_or(""),
        None => at.rsplit_once(':').map_or(at, |(h, _)| h),
    }
}

/// This machine's own name for itself: `localhost`, a loopback address.
fn local(name: &str) -> bool {
    let n = name.trim_end_matches('.').to_ascii_lowercase();
    n == "localhost" || n.ends_with(".localhost") || n.parse::<IpAddr>().is_ok_and(|a| a.is_loopback())
}

fn of(h: &HeaderMap, name: header::HeaderName) -> Option<&str> {
    h.get(name).map(|v| v.to_str().unwrap_or("?"))
}

/// Whether a request without a key is let in, by the page it comes from. `origins`: those the server was told to let in ("*": any).
pub fn page(h: &HeaderMap, origins: &[String]) -> Result<(), &'static str> {
    const NO: &str = "a page of another site: set an API key (or, with korat-serve serve, let it in with --allowed-origins)";
    let Some(origin) = of(h, header::ORIGIN) else { return Ok(()) };
    if origins.iter().any(|a| a == "*" || a == origin) {
        return Ok(());
    }
    match origin.split_once("://") {
        // (its own page: a name could be anybody's that means this address for now, an address is what it is)
        Some(("http" | "https", at)) => {
            let own = of(h, header::HOST).is_some_and(|h| h.eq_ignore_ascii_case(at));
            if own && (local(host(at)) || host(at).parse::<IpAddr>().is_ok()) { Ok(()) } else { Err(NO) }
        }
        // (a program made with a browser's parts: app://.., tauri://.., an extension; "null": a page that hides where it is from)
        Some(_) => Ok(()),
        None => Err(NO),
    }
}

/// The local interface: by this machine's own name, and from no page of another site.
pub fn studio(h: &HeaderMap) -> Result<(), &'static str> {
    match of(h, header::HOST) {
        Some(at) if !local(host(at)) => Err("the studio interface is this machine's own: ask it as localhost or 127.0.0.1 (from elsewhere through an ssh tunnel)"),
        _ => page(h, &[]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h(host: &str, origin: Option<&str>) -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert(header::HOST, host.parse().unwrap());
        origin.map(|o| h.insert(header::ORIGIN, o.parse().unwrap()));
        h
    }

    #[test]
    fn pages_of_other_sites_stay_out() {
        for (at, from, inside) in [
            ("127.0.0.1:8000", None, true),
            ("box.example:8000", None, true),
            ("127.0.0.1:8000", Some("http://127.0.0.1:8000"), true),
            ("[::1]:8000", Some("http://[::1]:8000"), true),
            ("localhost:8000", Some("http://localhost:8000"), true),
            ("192.168.1.7:8000", Some("http://192.168.1.7:8000"), true),
            ("127.0.0.1:8000", Some("https://evil.example"), false),
            ("127.0.0.1:8000", Some("http://127.0.0.1:8001"), false),
            ("127.0.0.1:8000", Some("null"), false),
            // (a name that means this address for the moment)
            ("evil.example:8000", Some("http://evil.example:8000"), false),
            ("127.0.0.1:8000", Some("app://obsidian.md"), true),
        ] {
            assert_eq!(page(&h(at, from), &[]).is_ok(), inside, "{at} {from:?}");
        }
        let good = ["https://good.example".to_owned()];
        assert!(page(&h("x:1", Some("https://good.example")), &good).is_ok() && page(&h("x:1", Some("https://good.example.evil.example")), &good).is_err());
        assert!(page(&h("x:1", Some("null")), &["*".into()]).is_ok());
    }

    #[test]
    fn the_local_interface_has_local_names() {
        for (at, inside) in [("127.0.0.1:8300", true), ("127.5.0.1", true), ("LOCALHOST:8300", true), ("korat.localhost:1", true), ("[::1]:8300", true), ("evil.example:8300", false), ("127.0.0.1.evil.example:8300", false), ("192.168.1.7:8300", false), ("", false)] {
            assert_eq!(studio(&h(at, None)).is_ok(), inside, "{at}");
        }
        assert!(studio(&h("127.0.0.1:8300", Some("https://evil.example"))).is_err() && studio(&HeaderMap::new()).is_ok());
    }
}
