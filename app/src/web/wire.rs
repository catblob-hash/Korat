//! A page's requests to `korat-web`: each waits for its answer, as a read of a disk does (every thread of a page is a worker of its own,
//! where that is allowed; the page itself never waits).

#[link(wasm_import_module = "page")]
unsafe extern "C" {
    /// Asks, and waits: `head` is the method, the address and any headers, a line each. The status (0: nobody answered), and how long the
    /// answer's head and body are; they are taken with `answer`.
    #[link_name = "ask"]
    fn ask_page(head: *const u8, head_len: usize, body: *const u8, body_len: usize, sizes: *mut [usize; 2]) -> u32;
    fn answer(head: *mut u8, body: *mut u8);
    /// Something for the page to do, as JSON (`main.js`: `told`).
    fn tell(words: *const u8, len: usize);
    /// A file for the browser to download, and a picture for its clipboard.
    #[link_name = "save"]
    fn save_page(name: *const u8, name_len: usize, data: *const u8, len: usize);
    #[link_name = "copy_png"]
    fn copy_page(data: *const u8, len: usize);
    /// So many more saves (or fewer) are on their way: the page is not left while there are any.
    #[link_name = "saving"]
    fn saving_page(by: i32);
}

pub fn saving(by: i32) {
    // SAFETY: a plain call
    unsafe { saving_page(by) };
}

pub fn save(name: &str, bytes: &[u8]) {
    // SAFETY: the page copies both while it is called
    unsafe { save_page(name.as_ptr(), name.len(), bytes.as_ptr(), bytes.len()) };
}

pub fn copy_png(png: &[u8]) {
    // SAFETY: as above
    unsafe { copy_page(png.as_ptr(), png.len()) };
}

pub struct Answer {
    /// 0: nobody answered.
    pub status: u32,
    pub head: String,
    pub body: Vec<u8>,
}

fn once(method: &str, url: &str, headers: &str, body: &[u8]) -> Answer {
    let head = format!("{method}\n{url}\n{headers}");
    let mut sizes = [0usize; 2];
    // SAFETY: the page reads the request while it is called and writes the two sizes; then it writes as much as it said
    unsafe {
        let status = ask_page(head.as_ptr(), head.len(), body.as_ptr(), body.len(), &mut sizes);
        let (mut head, mut body) = (vec![0u8; sizes[0]], vec![0u8; sizes[1]]);
        answer(head.as_mut_ptr(), body.as_mut_ptr());
        Answer { status, head: String::from_utf8_lossy(&head).into_owned(), body }
    }
}

/// Asks, and asks once more when nobody answered (a connection that was closed meanwhile), where that does no harm. The thread that saves
/// asks for as long as it takes: what it has is nowhere else until then (after a moment the page is covered, so it does not pile up).
pub fn ask(method: &str, url: &str, headers: &str, body: &[u8]) -> Answer {
    let saves = std::thread::current().name() == Some(crate::app::WRITER);
    let file = url.starts_with("/web/do?");
    let mut tries = 0;
    loop {
        let r = once(method, url, headers, body);
        // (a proxy says so when nobody is behind it)
        let nobody = r.status == 0 || saves && matches!(r.status, 502..=504);
        if !nobody || method == "POST" && !(file && saves) || tries > 0 && !saves {
            // (gone by the second time: it was done the first, and only the answer was lost)
            return if tries > 0 && file && r.status == 404 { Answer { status: 200, ..r } } else { r };
        }
        tries += 1;
        std::thread::sleep(std::time::Duration::from_millis(300 * tries.min(7)));
    }
}

pub fn say(what: &serde_json::Value) {
    let words = what.to_string();
    // SAFETY: the page reads the words while it is called
    unsafe { tell(words.as_ptr(), words.len()) };
}

/// A header of an answer's head, by its name in small letters.
pub fn header<'a>(head: &'a str, name: &str) -> Option<&'a str> {
    head.lines().filter_map(|l| l.split_once(':')).find(|(k, _)| k.trim().eq_ignore_ascii_case(name)).map(|(_, v)| v.trim())
}

/// A text as a part of an address.
pub fn escaped(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' | b'/' => out.push(b as char),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}
