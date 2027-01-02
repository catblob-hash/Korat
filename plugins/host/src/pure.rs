//! The arithmetic the safety of all this hangs on, by itself: small functions of numbers alone, which the tests go through value by value
//! (`cargo test --release -p korat-plugin-host --features sandbox every`).

/// The most a side of a picture may have.
pub const SIDE: u64 = 1 << 16;
/// The most bands a picture is cut into.
pub const BANDS: u64 = 256;

/// `at..at + len`, where that lies in `size`.
pub fn span(at: u64, len: u64, size: u64) -> Option<(u64, u64)> {
    let end = at.checked_add(len)?;
    (end <= size).then_some((at, end))
}

/// The bytes of a picture of these sides, `px` a pixel (1 or 4).
pub fn picture(w: u64, h: u64, px: u64) -> Option<u64> {
    ((1..=SIDE).contains(&w) && (1..=SIDE).contains(&h)).then(|| w * h * px)
}

/// The bytes of a list of `count` things of `wide` numbers, four bytes each, where a plugin's memory could have as many (4 GB).
pub fn list(count: u64, wide: u64) -> Option<u64> {
    count.checked_mul(wide)?.checked_mul(4).filter(|n| *n <= 1 << 32)
}

/// Rows `first..end` of a picture `height` high, seen as `top..bottom`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Band {
    pub first: u64,
    pub end: u64,
    pub top: u64,
    pub bottom: u64,
    pub height: u64,
}

/// Band `k` of `count`, with `margin` rows more on either side where there are any.
pub fn band(height: u64, count: u64, k: u64, margin: u64) -> Band {
    let (first, end) = (height * k / count, height * (k + 1) / count);
    Band { first, end, top: first.saturating_sub(margin), bottom: end.saturating_add(margin).min(height), height }
}

/// How many bands a picture is worth.
pub fn bands(height: u64, margin: u64, cores: u64, calls: u64) -> u64 {
    // (fewer rows than this are not worth one)
    let least = margin.saturating_mul(2).max(64);
    (cores / calls.max(1)).min(BANDS).clamp(1, (height / least).max(1))
}

/// A number as WebAssembly writes it, and what follows.
pub fn leb(b: &[u8]) -> Option<(usize, &[u8])> {
    let mut v = 0usize;
    for (i, x) in b.iter().take(5).enumerate() {
        v |= usize::from(x & 0x7f) << (7 * i);
        if x & 0x80 == 0 {
            return Some((v, &b[i + 1..]));
        }
    }
    None
}

/// Whether a name leads to something inside a folder, on every system: parts with `/` between them, none of them empty, `.` or `..`, nothing that means
/// a drive, a stream or a device somewhere.
pub fn inside(name: &str) -> bool {
    name.len() <= 1024 && name.split('/').all(part)
}

fn part(p: &str) -> bool {
    // (Windows drops points and spaces at the end of a name, and has names that are devices, whatever ending they have)
    const DEVICES: [&str; 6] = ["con", "prn", "aux", "nul", "conin$", "conout$"];
    let stem = p.split('.').next().unwrap_or("").trim_end().to_ascii_lowercase();
    let numbered = |s: &str| ["com", "lpt"].iter().any(|d| s.strip_prefix(d).is_some_and(|n| n.chars().count() == 1));
    !p.is_empty() && !p.ends_with(['.', ' ']) && !p.starts_with(' ') && !p.contains(['\\', ':', '*', '?', '"', '<', '>', '|']) && !p.chars().any(char::is_control) && !DEVICES.contains(&stem.as_str()) && !numbered(&stem)
}

/// The host an address leads to, where it is an ordinary page of the web and shows itself for what it is: `https`, a name people can read, no login
/// before it, no port, no machine of the user's own network, and short enough to be read to its end where it is shown.
pub fn address(url: &str) -> Option<&str> {
    const NEAR: [&str; 7] = ["local", "localhost", "lan", "home", "internal", "intranet", "arpa"];
    let rest = url.strip_prefix("https://").filter(|_| url.len() <= 512)?;
    let host = &rest[..rest.find(['/', '?', '#']).unwrap_or(rest.len())];
    let parts: Vec<&str> = host.split('.').collect();
    let part = |p: &&str| (1..=63).contains(&p.len()) && p.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-') && !p.starts_with('-') && !p.ends_with('-') && !p.starts_with("xn--");
    // (a last part of letters: no address of numbers)
    let last = parts.last().filter(|p| p.len() >= 2 && p.bytes().all(|b| b.is_ascii_lowercase()) && !NEAR.contains(p));
    (host.len() <= 32 && parts.len() >= 2 && last.is_some() && parts.iter().all(part) && plain(rest)).then_some(host)
}

/// What an address is written with; nothing in it ends a line or a quote.
fn plain(s: &str) -> bool {
    s.bytes().all(|b| b.is_ascii_graphic() && !br#""<>\^`{|}'"#.contains(&b))
}

/// A path that leads down, however often a server on its way takes the signs apart: nothing in it goes up, and nothing in it is hidden.
fn down(path: &str) -> bool {
    let low = path.to_ascii_lowercase();
    let hidden = low.split('%').skip(1).any(|c| c.len() < 2 || matches!(&c.as_bytes()[..2], b"2e" | b"2f" | b"25" | b"5c" | b"3b" | b"7f" | [b'0' | b'1', _]) || !c.as_bytes()[..2].iter().all(u8::is_ascii_hexdigit));
    !hidden && !path.starts_with('/') && !path.contains("//") && !path.contains(';') && path.split('/').all(|p| !p.starts_with('.'))
}

/// Whether requests can go to what lies beneath this address: a page's ([`address`]) with a path, and nothing after it.
pub fn base(url: &str) -> bool {
    address(url).and_then(|host| url[8 + host.len()..].strip_prefix('/')).is_some_and(|path| !path.contains(['?', '#']) && down(path))
}

/// Whether an address lies beneath one of [`base`]'s: what follows a base that ends with `/` leads further down; after any other there is a
/// question, or nothing.
pub fn beneath(base: &str, url: &str) -> bool {
    let rest = url.strip_prefix(base).filter(|r| base.ends_with('/') || r.is_empty() || r.starts_with('?'));
    rest.is_some_and(|r| url.len() <= 8192 && plain(r) && !r.contains('#') && down(r.split('?').next().unwrap_or("")))
}

/// Whether an address of the network is one of the world's, and none of this machine's or of the networks it is in. (198.18.0.0/15 is taken for
/// one: programs that lead a machine's connections elsewhere give every name an address of those.)
pub fn public(ip: std::net::IpAddr) -> bool {
    match ip.to_canonical() {
        std::net::IpAddr::V4(ip) => !matches!(ip.octets(), [0 | 10 | 127 | 224..=255, ..] | [100, 64..=127, ..] | [169, 254, ..] | [172, 16..=31, ..] | [192, 168, ..] | [192, 0, 0, _]),
        std::net::IpAddr::V6(ip) => matches!(ip.segments(), [0x2000..=0x3fff, ..]) && !matches!(ip.segments(), [0x2002, ..] | [0x2001, 0, ..]),
    }
}

/// A text as it leaves a plugin: letters, lines and tabs. What only a terminal or a layout obeys (escapes, bells, turned directions) is not text.
pub fn text(s: &str) -> String {
    // (most of a long one is of signs that all stay)
    if s.bytes().all(|b| (0x20..0x7f).contains(&b) || b == b'\n' || b == b'\t') {
        return s.to_owned();
    }
    s.replace("\r\n", "\n").chars().filter(|c| matches!(c, '\n' | '\t') || !c.is_control() && !matches!(c, '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}' | '\u{feff}' | '\u{fffe}' | '\u{ffff}')).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn over(n: u64, f: impl Fn(u64) + Sync) {
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get()) as u64;
        std::thread::scope(|s| (0..cores).for_each(|c| { let f = &f; s.spawn(move || (c..n).step_by(cores as usize).for_each(f)); }));
    }

    /// Every height a picture can have, in every number of bands: they lie end to end from the first row to the last, none empty, so no two write
    /// one byte and no byte is left out.
    #[test]
    fn every_picture_is_covered_once() {
        over(SIDE, |h| {
            let h = h + 1;
            for count in 1..=bands(h, 0, BANDS, 1) {
                let mut at = 0;
                for k in 0..count {
                    let b = band(h, count, k, 0);
                    assert!(b.first == at && b.end > at, "{b:?} of {count}");
                    at = b.end;
                }
                assert_eq!(at, h);
            }
        });
    }

    /// A list is as long as what is in it, and never past what a memory of 4 GB has, whatever it says of itself.
    #[test]
    fn a_list_is_no_longer_than_a_memory() {
        for wide in 1..=16u64 {
            for count in (0..1000).chain((0..64).flat_map(|b| [(1u64 << b) - 1, 1 << b, (1 << b) + 1])).chain([u64::MAX / 4, u64::MAX / 4 + 1, u64::MAX / wide, u64::MAX]) {
                let real = u128::from(count) * u128::from(wide) * 4;
                assert_eq!(list(count, wide).map(u128::from), (real <= 1 << 32).then_some(real), "{count} of {wide}");
            }
        }
    }

    /// Every margin a definition can ask for: what a band sees is in the picture and has the band in it, and it sees all the margin there is.
    #[test]
    fn every_margin_stays_in_the_picture() {
        over(1024, |h| {
            let h = h + 1;
            for margin in (0..=h + 1).chain([u64::MAX - 1, u64::MAX]) {
                let count = bands(h, margin, BANDS, 1);
                assert!((1..=BANDS).contains(&count));
                for k in 0..count {
                    let b = band(h, count, k, margin);
                    assert!(b.top <= b.first && b.end <= b.bottom && b.bottom <= h, "{b:?}");
                    assert!((b.top == 0 || b.first - b.top == margin) && (b.bottom == h || b.bottom - b.end == margin), "{b:?}");
                }
            }
        });
        for cores in 0..=300 { for calls in 0..=300 { assert!((1..=BANDS).contains(&bands(SIDE, 0, cores, calls))); } }
    }

    /// Every pair of sides: the size is right as whole numbers have it, and what is no picture has none.
    #[test]
    fn every_picture_has_its_size() {
        over(SIDE + 2, |w| for h in 0..SIDE + 2 {
            let right = w >= 1 && h >= 1 && w <= SIDE && h <= SIDE;
            assert_eq!(picture(w, h, 4).map(u128::from), right.then(|| u128::from(w) * u128::from(h) * 4));
        });
        for far in [u64::MAX, 1 << 63, 1 << 33, SIDE + 1] { assert!(picture(far, 1, 4).is_none() && picture(1, far, 4).is_none() && picture(far, far, 1).is_none()); }
    }

    /// Places around every power of two, where sums carry and wrap: a span is taken exactly when all of it is there. (`span` compares and adds and
    /// nothing else, so what decides is on which side of these it is.)
    #[test]
    fn every_span_is_inside() {
        let mut near: Vec<u64> = (0..64).flat_map(|b| (-3i64..=3).map(move |d| (1u64 << b).wrapping_add(d as u64))).chain(0..40).chain((0..40).map(|d| u64::MAX - d)).collect();
        near.sort_unstable();
        near.dedup();
        over(near.len() as u64, |i| for &len in &near { for &size in &near {
            let at = near[i as usize];
            assert_eq!(span(at, len, size).is_some(), u128::from(at) + u128::from(len) <= u128::from(size), "{at} {len} {size}");
        } });
    }

    /// Every start of a number up to three bytes, and what the fourth and fifth can do: never past the end, never more than was there.
    #[test]
    fn every_number_ends() {
        over(1 << 24, |n| {
            let b = n.to_le_bytes();
            for len in 0..=3 {
                if let Some((v, rest)) = leb(&b[..len]) {
                    let used = len - rest.len();
                    assert!(used >= 1 && v < 1 << (7 * used) && b[..used - 1].iter().all(|x| x & 0x80 != 0) && b[used - 1] & 0x80 == 0);
                }
            }
        });
        for last in 0..=255u8 {
            let long = [0xff, 0xff, 0xff, 0xff, last];
            assert_eq!(leb(&long).map(|x| x.1.len()), (last & 0x80 == 0).then_some(0));
        }
    }

    /// Every name of up to seven of the signs that matter, walked as a system walks it: one that is let in never leaves the folder, on Windows or
    /// elsewhere, and never names a drive or a stream.
    #[test]
    fn every_name_stays_inside() {
        const SIGNS: [char; 7] = ['.', '/', '\\', ':', 'a', ' ', '\0'];
        over(7u64.pow(7), |n| {
            for len in 0..=7u32 {
                if n >= 7u64.pow(len) { continue }
                let name: String = (0..len).map(|i| SIGNS[(n / 7u64.pow(i) % 7) as usize]).collect();
                if !inside(&name) { continue }
                let mut deep = 0i32;
                for p in name.split(['/', '\\']) {
                    // (as Windows reads a part: what it ends in is dropped)
                    match p.trim_end_matches(['.', ' ']) { "" if p.starts_with("..") => deep -= 1, "" => panic!("{name:?}: a part that is none"), _ => deep += 1 }
                    assert!(deep > 0, "{name:?} leaves");
                }
                assert!(!name.starts_with('/') && !name.contains([':', '\\', '\0']), "{name:?}");
            }
        });
        for good in ["a", "a/b.safetensors", "模型/喵.gguf", "a b/c-1_2.look", "console.txt", "comet", "..a", "a..b"] { assert!(inside(good), "{good}"); }
        for bad in ["", "/a", "a/", "..", "a/../b", ".", "./a", "~/../x\0", "C:/x", "C:x", "\\\\host\\share", "a\\b", "nul", "NUL.txt", "a/Com1.bin", "lpt9", "aux .x", "x:stream", "a.", "a ", " a"] { assert!(!inside(bad), "{bad:?}"); }
    }

    /// Every sign there is, by itself and beside others: what comes out has none that is not a letter, a line or a tab, and letters stay.
    #[test]
    fn every_sign_of_a_text() {
        over(0x11_0000, |n| {
            let Some(c) = char::from_u32(n as u32) else { return };
            let said = text(&format!("a{c}喵"));
            assert!(said.starts_with('a') && said.ends_with('喵') && said.chars().count() <= 3);
            assert!(said.chars().all(|c| c == '\n' || c == '\t' || !c.is_control()), "{n:x}");
            if c.is_alphanumeric() || c == ' ' || c == '\n' || c == '\t' { assert!(said.contains(c), "{n:x}"); }
        });
        assert_eq!(text("a\r\nb\u{1b}[31mc\u{202e}d\u{7}"), "a\nb[31mcd");
    }

    /// Every address of up to seven of the signs that decide where one leads: what is let in leads to the host it is said to lead to, however it is
    /// read, and that is a name with a dot, no number, no login, no port.
    #[test]
    fn every_address_leads_where_it_says() {
        const SIGNS: [char; 9] = ['a', '.', '-', '@', ':', '/', '\\', '1', '?'];
        over(9u64.pow(7), |n| {
            let rest: String = (0..7).map(|i| SIGNS[(n / 9u64.pow(i) % 9) as usize]).collect();
            for len in 0..=7 {
                let url = format!("https://{}", &rest[..len]);
                let Some(host) = address(&url) else { continue };
                // (as a browser reads it: up to the first of these, what stands before an @ is a login, what follows a : a port)
                let all = url[8..].split(['/', '\\', '?', '#']).next().unwrap();
                assert!(all == host && !all.contains(['@', ':']) && host.contains('.') && host.ends_with("aa") && !url.contains('\\'), "{url} -> {host}");
            }
        });
        assert_eq!(address("https://github.com/korat-org/Korat?tab=readme#top"), Some("github.com"));
        for bad in ["http://github.com", "https://github.com@evil.com/x", "https://user:x@github.com", "https://github.com:8443/", "https://192.168.1.1/", "https://[::1]/", "https://localhost/", "https://router.local/", "https://nas.lan", "https://intranet/x", "https://GitHub.com",
            "https://xn--gthub-n4a.com/", "https://g\u{456}thub.com/", "https://github.com/a b", "https://github.com/\n", "https://github.com/\"x", "https://github.com.login.session.of-somebody-else.com/", "file:///etc/passwd", "javascript:alert(1)", "https:github.com", "https:///github.com", " https://github.com", ""] {
            assert_eq!(address(bad), None, "{bad}");
        }
    }

    /// Every way to go on from a base, of up to seven of the signs that lead somewhere: what is let through is still beneath it when a server has
    /// taken the signs apart as often as it goes, read `\\` as `/`, dropped what stands behind `;` and gone up where it says so.
    #[test]
    fn every_request_stays_beneath_its_base() {
        const SIGNS: [char; 12] = ['a', '/', '.', '%', '2', 'e', 'f', '5', 'c', '?', ';', '\\'];
        fn as_a_server_reads_it(path: &str) -> String {
            let mut p = path.as_bytes().to_vec();
            loop {
                let mut out = Vec::with_capacity(p.len());
                let mut i = 0;
                while i < p.len() {
                    match p.get(i + 1..i + 3).and_then(|h| std::str::from_utf8(h).ok()).and_then(|h| u8::from_str_radix(h, 16).ok()).filter(|_| p[i] == b'%') {
                        Some(b) => { out.push(b); i += 3 }
                        None => { out.push(p[i]); i += 1 }
                    }
                }
                if out == p { break }
                p = out;
            }
            let p = String::from_utf8_lossy(&p).replace('\\', "/");
            let mut at: Vec<&str> = Vec::new();
            for part in p.split('/').map(|x| x.split(';').next().unwrap()) {
                match part { "" | "." => {} ".." => drop(at.pop()), x => at.push(x) }
            }
            format!("/{}", at.join("/"))
        }
        over(12u64.pow(7), |n| {
            let mut rest = [0u8; 7];
            let mut n = n;
            for b in &mut rest {
                *b = SIGNS[(n % 12) as usize] as u8;
                n /= 12;
            }
            let rest = std::str::from_utf8(&rest).unwrap();
            for base in ["https://a.bc/x/", "https://a.bc/x"] {
                let url = [base, rest].concat();
                if beneath(base, &url) {
                    let path = url["https://a.bc".len()..].split('?').next().unwrap();
                    let is = as_a_server_reads_it(path);
                    assert!(is == "/x" || base.ends_with('/') && is.starts_with("/x/"), "{url} -> {is}");
                }
            }
        });
        for (base, url) in [("https://a.bc/x/", "https://a.bc/x/12.jpg?q=a%2fb/../c"), ("https://a.bc/x", "https://a.bc/x?q=%25"), ("https://a.bc/", "https://a.bc/a%20b/c.d"), ("https://a.bc/x/", "https://a.bc/x/")] {
            assert!(beneath(base, url), "{base} {url}");
        }
        for (base, url) in [("https://a.bc/x", "https://a.bc/xy"), ("https://a.bc/x", "https://a.bc/x/y"), ("https://a.bc/x/", "https://a.bc.evil.com/x/"), ("https://a.bc/x/", "http://a.bc/x/y"), ("https://a.bc/x/", "https://a.bc/x/y#z"), ("https://a.bc/x/", "https://a.bc/x/a\r\nHost: b"),
            ("https://a.bc/x/", "https://a.bc/x/a b"), ("https://a.bc/", "https://a.bc//evil.com/")] {
            assert!(!beneath(base, url), "{base} {url}");
        }
        assert!(base("https://a.bc/") && base("https://a.bc/x/y.php"));
        for bad in ["https://a.bc", "https://a.bc/x?y", "https://a.bc/x#y", "https://a.bc/../x", "https://a.bc//x", "http://a.bc/", "https://a.bc:8/", "https://10.0.0.1/", ""] {
            assert!(!base(bad), "{bad}");
        }
    }

    /// Every network of IPv4 there is, against what the standard library says of its kind.
    #[test]
    fn no_address_nearby_is_public() {
        over(1 << 24, |n| {
            let ip = std::net::Ipv4Addr::from((n as u32) << 8 | 7);
            let shared = ip.octets()[0] == 100 && ip.octets()[1] & 0xc0 == 64;
            let near = ip.is_private() || ip.is_loopback() || ip.is_link_local() || ip.is_multicast() || ip.octets()[0] == 0 || ip.octets()[0] >= 240 || shared || ip.octets()[..3] == [192, 0, 0];
            assert_eq!(public(ip.into()), !near, "{ip}");
            assert_eq!(public(ip.to_ipv6_mapped().into()), !near, "{ip}");
        });
        for (ip, is) in [("2606:4700::1111", true), ("::1", false), ("::", false), ("fe80::1", false), ("fd00::1", false), ("ff02::1", false), ("2002:7f00:1::", false), ("2001:0:1::", false), ("64:ff9b::a00:1", false)] {
            assert_eq!(public(ip.parse().unwrap()), is, "{ip}");
        }
    }
}
