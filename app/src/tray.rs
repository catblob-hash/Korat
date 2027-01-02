//! The app's place in the menu bar (macOS) or the notification area (Windows): it stays there with its window closed, the
//! Agent and the instance open going on, and a menu there brings the window back or ends it all. Linux has no such place
//! every desktop shows, so closing the window ends the app there.
//!
//! Also what comes with an app that goes on without a window: a press on its icon in the Dock, and starting it a second
//! time, both show the window of the one there is ([`already_open`]).

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// What is asked of the app from there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ask {
    Show,
    Quit,
}

static HEARS: OnceLock<Box<dyn Fn(Ask) + Send + Sync>> = OnceLock::new();
/// The app is on its way out: one started now is not told that this one is there.
static LEAVING: AtomicBool = AtomicBool::new(false);

pub fn leaving() {
    LEAVING.store(true, Ordering::SeqCst);
}

#[cfg_attr(not(any(target_os = "macos", windows)), allow(dead_code))]
fn ask(what: Ask) {
    if let Some(f) = HEARS.get() {
        f(what);
    }
}

/// The icon there, for as long as this lives.
pub struct Tray(#[allow(dead_code)] here::Icon);

impl Tray {
    /// Puts it there; `hears` is told what is asked. On the main thread, once the event loop runs. None: there is no such place.
    pub fn new(hears: impl Fn(Ask) + Send + Sync + 'static) -> Option<Tray> {
        let _ = HEARS.set(Box::new(hears));
        here::Icon::new().map(Tray)
    }

    /// Debug builds: a press on its menu's first line, or on its last one (`KORAT_DEV_TRAY`).
    #[cfg(all(debug_assertions, target_os = "macos"))]
    pub fn press(&self, last: bool) {
        self.0.press(if last { 2 } else { 0 });
    }
}

#[cfg_attr(not(any(target_os = "macos", windows)), allow(dead_code))]
fn words() -> [std::sync::Arc<str>; 2] {
    [crate::i18n::tr("打开 Korat"), crate::i18n::tr("退出 Korat")]
}

// ---------------------------------------------------------------- one of a kind

/// Which program this is: another build of it on the same data folder is not the one that is open.
fn build() -> String {
    let exe = std::env::current_exe().unwrap_or_default();
    let made = std::fs::metadata(&exe).and_then(|m| m.modified()).ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_millis());
    format!("{} {made}", exe.display())
}

/// Whether this very program is open already on this data folder: its window is shown then, and this one has nothing left
/// to do. Otherwise `show` is told when another one is started later.
pub fn already_open(data_dir: &Path, show: impl Fn() + Send + 'static) -> bool {
    let (file, me) = (data_dir.join("open"), build());
    if let Ok(text) = std::fs::read_to_string(&file)
        && let Some((port, key)) = text.lines().next().and_then(|l| l.split_once(' '))
        && text.lines().nth(1) == Some(&me)
        && let Ok(port) = port.parse::<u16>()
        && call(port, key)
    {
        return true;
    }
    let mut key = [0u8; 16];
    if getrandom::fill(&mut key).is_err() {
        return false;
    }
    let key: String = key.iter().map(|b| format!("{b:02x}")).collect();
    let Ok(l) = TcpListener::bind(("127.0.0.1", 0)) else { return false };
    let Ok(at) = l.local_addr() else { return false };
    let _ = std::fs::create_dir_all(data_dir);
    let _ = std::fs::write(&file, format!("{} {key}\n{me}\n", at.port()));
    std::thread::spawn(move || {
        for mut c in l.incoming().flatten() {
            let _ = c.set_read_timeout(Some(Duration::from_secs(1)));
            let mut said = vec![0u8; key.len()];
            if c.read_exact(&mut said).is_ok() && said == key.as_bytes() && !LEAVING.load(Ordering::SeqCst) {
                show();
                let _ = c.write_all(b"ok");
            }
        }
    });
    false
}

fn call(port: u16, key: &str) -> bool {
    let Ok(mut c) = TcpStream::connect_timeout(&([127, 0, 0, 1], port).into(), Duration::from_millis(500)) else { return false };
    let _ = c.set_read_timeout(Some(Duration::from_secs(2)));
    let mut said = [0u8; 2];
    c.write_all(key.as_bytes()).is_ok() && c.read_exact(&mut said).is_ok() && &said == b"ok"
}

// ---------------------------------------------------------------- macOS

#[cfg(target_os = "macos")]
mod here {
    use std::ffi::CString;
    use std::sync::OnceLock;

    use objc2::declare::ClassBuilder;
    use objc2::runtime::{AnyClass, AnyObject, Bool, Sel};
    use objc2::{Encode, Encoding, class, msg_send, sel};

    use super::{Ask, ask, words};

    /// The mark alone, black on nothing: the menu bar colours it itself (`Korat-Profile/build.py`).
    const MARK: &[u8] = include_bytes!("../icons/menubar.png");

    pub struct Icon {
        item: *mut AnyObject,
    }

    #[repr(C)]
    struct Size(f64, f64);

    // SAFETY: two CGFloats under this name
    unsafe impl Encode for Size {
        const ENCODING: Encoding = Encoding::Struct("CGSize", &[f64::ENCODING, f64::ENCODING]);
    }

    unsafe extern "C" fn show(_: *mut AnyObject, _: Sel, _: *mut AnyObject) {
        ask(Ask::Show);
    }

    unsafe extern "C" fn quit(_: *mut AnyObject, _: Sel, _: *mut AnyObject) {
        ask(Ask::Quit);
    }

    /// The menu opens: in the language of now.
    unsafe extern "C" fn renew(_: *mut AnyObject, _: Sel, menu: *mut AnyObject) {
        let [open, leave] = words();
        for (at, name) in [(0isize, open), (2, leave)] {
            // SAFETY: the menu made in `new`, which has these items
            unsafe {
                let item: *mut AnyObject = msg_send![menu, itemAtIndex: at];
                let _: () = msg_send![item, setTitle: string(&name)];
            }
        }
    }

    /// A press on the icon in the Dock (or the app opened again): the window, if it is not there.
    unsafe extern "C" fn reopen(_: *mut AnyObject, _: Sel, _: *mut AnyObject, visible: Bool) -> Bool {
        if !visible.as_bool() {
            ask(Ask::Show);
        }
        Bool::YES
    }

    fn string(s: &str) -> *mut AnyObject {
        let s = CString::new(s).unwrap_or_default();
        // SAFETY: a class method that copies a C string
        unsafe { msg_send![class!(NSString), stringWithUTF8String: s.as_ptr()] }
    }

    fn target_class() -> &'static AnyClass {
        static CLASS: OnceLock<&'static AnyClass> = OnceLock::new();
        CLASS.get_or_init(|| {
            let mut c = ClassBuilder::new("KoratTray", class!(NSObject)).expect("no other class of this name");
            // SAFETY: each takes the one object its selector says
            unsafe {
                c.add_method(sel!(show:), show as unsafe extern "C" fn(_, _, _));
                c.add_method(sel!(quit:), quit as unsafe extern "C" fn(_, _, _));
                c.add_method(sel!(menuNeedsUpdate:), renew as unsafe extern "C" fn(_, _, _));
            }
            c.register()
        })
    }

    impl Icon {
        pub fn new() -> Option<Icon> {
            hear_the_dock();
            // SAFETY: AppKit's own calls on the main thread, on objects made here or shared ones that are always there; the
            // status item keeps its menu, and the target (kept for good: there is one) outlives both
            unsafe {
                let bar: *mut AnyObject = msg_send![class!(NSStatusBar), systemStatusBar];
                // (NSSquareStatusItemLength)
                let item: *mut AnyObject = msg_send![bar, statusItemWithLength: -2.0f64];
                if item.is_null() {
                    return None;
                }
                let _: *mut AnyObject = msg_send![item, retain];
                let target: *mut AnyObject = msg_send![target_class(), new];
                let data: *mut AnyObject = msg_send![class!(NSData), dataWithBytes: MARK.as_ptr().cast::<std::ffi::c_void>(), length: MARK.len()];
                let image: *mut AnyObject = msg_send![class!(NSImage), alloc];
                let image: *mut AnyObject = msg_send![image, initWithData: data];
                if !image.is_null() {
                    let _: () = msg_send![image, setSize: Size(18.0, 18.0)];
                    let _: () = msg_send![image, setTemplate: true];
                    let button: *mut AnyObject = msg_send![item, button];
                    let _: () = msg_send![button, setImage: image];
                    let _: () = msg_send![button, setAccessibilityLabel: string("Korat")];
                    let _: () = msg_send![image, release];
                }
                let menu: *mut AnyObject = msg_send![class!(NSMenu), new];
                let [open, leave] = words();
                for (name, action) in [(open, Some(sel!(show:))), ("".into(), None), (leave, Some(sel!(quit:)))] {
                    let row: *mut AnyObject = match action {
                        None => msg_send![class!(NSMenuItem), separatorItem],
                        Some(action) => {
                            let row: *mut AnyObject = msg_send![menu, addItemWithTitle: string(&name), action: action, keyEquivalent: string("")];
                            let _: () = msg_send![row, setTarget: target];
                            continue;
                        }
                    };
                    let _: () = msg_send![menu, addItem: row];
                }
                let _: () = msg_send![menu, setDelegate: target];
                let _: () = msg_send![item, setMenu: menu];
                let _: () = msg_send![menu, release];
                Some(Icon { item })
            }
        }
    }

    #[cfg(debug_assertions)]
    impl Icon {
        /// What a press on a line of the menu does, once the menu is as it opens.
        pub fn press(&self, at: isize) {
            // SAFETY: the item made in `new`, with its menu and its button, on the main thread
            unsafe {
                let menu: *mut AnyObject = msg_send![self.item, menu];
                let _: () = msg_send![menu, update];
                renew(std::ptr::null_mut(), sel!(menuNeedsUpdate:), menu);
                let row: *mut AnyObject = msg_send![menu, itemAtIndex: at];
                let title: *mut AnyObject = msg_send![row, title];
                let title: *const std::ffi::c_char = msg_send![title, UTF8String];
                let button: *mut AnyObject = msg_send![self.item, button];
                let image: *mut AnyObject = msg_send![button, image];
                let (on, shown): (bool, bool) = (msg_send![row, isEnabled], msg_send![self.item, isVisible]);
                eprintln!("dev-tray: {:?}, enabled {on}, the icon there {shown}, with its picture {}", std::ffi::CStr::from_ptr(title), !image.is_null());
                let _: () = msg_send![menu, performActionForItemAtIndex: at];
            }
        }
    }

    impl Drop for Icon {
        fn drop(&mut self) {
            // SAFETY: the item made and retained in `new`, on the main thread
            unsafe {
                let bar: *mut AnyObject = msg_send![class!(NSStatusBar), systemStatusBar];
                let _: () = msg_send![bar, removeStatusItem: self.item];
                let _: () = msg_send![self.item, release];
            }
        }
    }

    /// winit's application delegate says nothing of a press on the Dock's icon: it gets the method for it.
    fn hear_the_dock() {
        // SAFETY: `applicationShouldHandleReopen:hasVisibleWindows:` takes an object and a BOOL and answers a BOOL, as `reopen`
        // does; added to winit's own class, which has none. The delegate is set anew for AppKit to look at what it answers to;
        // winit keeps it alive.
        unsafe {
            let app: *mut AnyObject = msg_send![class!(NSApplication), sharedApplication];
            let delegate: *mut AnyObject = msg_send![app, delegate];
            if delegate.is_null() {
                return;
            }
            let class: *const AnyClass = msg_send![delegate, class];
            let imp = std::mem::transmute::<unsafe extern "C" fn(*mut AnyObject, Sel, *mut AnyObject, Bool) -> Bool, unsafe extern "C" fn()>(reopen);
            let types = if cfg!(target_arch = "aarch64") { c"B@:@B" } else { c"c@:@c" };
            objc2::ffi::class_addMethod(class as *mut objc2::ffi::objc_class, sel!(applicationShouldHandleReopen:hasVisibleWindows:).as_ptr(), Some(imp), types.as_ptr());
            let _: () = msg_send![app, setDelegate: std::ptr::null_mut::<AnyObject>()];
            let _: () = msg_send![app, setDelegate: delegate];
        }
    }
}

// ---------------------------------------------------------------- Windows

#[cfg(windows)]
mod here {
    use std::ptr;
    use std::sync::atomic::{AtomicU32, Ordering};

    use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, WPARAM};
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::UI::Shell::{NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NOTIFYICONDATAW, Shell_NotifyIconW};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        AppendMenuW, CreatePopupMenu, CreateWindowExW, DefWindowProcW, DestroyMenu, DestroyWindow, GetCursorPos, GetSystemMetrics, IMAGE_ICON, LR_SHARED, LoadImageW, MF_SEPARATOR, MF_STRING, PostMessageW, RegisterClassW, RegisterWindowMessageW,
        SM_CXSMICON, SM_CYSMICON, SetForegroundWindow, TPM_NONOTIFY, TPM_RETURNCMD, TPM_RIGHTBUTTON, TrackPopupMenu, WM_APP, WM_LBUTTONUP, WM_NULL, WM_RBUTTONUP, WNDCLASSW, WS_OVERLAPPED,
    };

    use super::{Ask, ask, words};

    /// What the icon tells its window with.
    const PRESSED: u32 = WM_APP + 1;
    /// The taskbar was made anew (Explorer started again): the icon has to be put there again.
    static TASKBAR: AtomicU32 = AtomicU32::new(0);

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }

    /// A window nobody sees, which hears of the icon. (Not a message-only one: those are not told of a new taskbar.)
    pub struct Icon(HWND);

    unsafe extern "system" fn heard(window: HWND, message: u32, w: WPARAM, l: LPARAM) -> LRESULT {
        match message {
            PRESSED => {
                match l as u32 {
                    WM_LBUTTONUP => ask(Ask::Show),
                    WM_RBUTTONUP => menu(window),
                    _ => {}
                }
                0
            }
            m if m != 0 && m == TASKBAR.load(Ordering::Relaxed) => {
                put(window);
                0
            }
            // SAFETY: what a window procedure was called with
            _ => unsafe { DefWindowProcW(window, message, w, l) },
        }
    }

    fn data(window: HWND) -> NOTIFYICONDATAW {
        // SAFETY: a plain structure of numbers, handles and characters, all of which may be zero
        let mut d: NOTIFYICONDATAW = unsafe { std::mem::zeroed() };
        d.cbSize = size_of::<NOTIFYICONDATAW>() as u32;
        d.hWnd = window;
        d.uID = 1;
        d
    }

    fn put(window: HWND) -> bool {
        let mut d = data(window);
        d.uFlags = NIF_ICON | NIF_MESSAGE | NIF_TIP;
        d.uCallbackMessage = PRESSED;
        for (to, from) in d.szTip.iter_mut().zip(wide("Korat")) {
            *to = from;
        }
        // SAFETY: korat.exe's own icon (group 1 of its resources), shared, so nothing to free; the structure is this call's
        unsafe {
            d.hIcon = LoadImageW(GetModuleHandleW(ptr::null()), ptr::without_provenance(1), IMAGE_ICON, GetSystemMetrics(SM_CXSMICON), GetSystemMetrics(SM_CYSMICON), LR_SHARED);
            Shell_NotifyIconW(NIM_ADD, &d) != 0
        }
    }

    fn menu(window: HWND) {
        let [open, leave] = words().map(|w| wide(&w));
        // SAFETY: a menu made and destroyed here, shown over a window of this thread; its words live until it is gone. (The
        // window has to be in front for a press elsewhere to close it, and to hear something after: as the documentation has it)
        let picked = unsafe {
            let menu = CreatePopupMenu();
            AppendMenuW(menu, MF_STRING, 1, open.as_ptr());
            AppendMenuW(menu, MF_SEPARATOR, 0, ptr::null());
            AppendMenuW(menu, MF_STRING, 2, leave.as_ptr());
            let mut at = POINT { x: 0, y: 0 };
            GetCursorPos(&mut at);
            SetForegroundWindow(window);
            let picked = TrackPopupMenu(menu, TPM_RETURNCMD | TPM_NONOTIFY | TPM_RIGHTBUTTON, at.x, at.y, 0, window, ptr::null());
            PostMessageW(window, WM_NULL, 0, 0);
            DestroyMenu(menu);
            picked
        };
        match picked {
            1 => ask(Ask::Show),
            2 => ask(Ask::Quit),
            _ => {}
        }
    }

    impl Icon {
        pub fn new() -> Option<Icon> {
            let class = wide("KoratTray");
            // SAFETY: a class with this module's procedure and a window of it, on the thread whose event loop hands it its messages
            unsafe {
                TASKBAR.store(RegisterWindowMessageW(wide("TaskbarCreated").as_ptr()), Ordering::Relaxed);
                let module = GetModuleHandleW(ptr::null());
                let mut c: WNDCLASSW = std::mem::zeroed();
                c.lpfnWndProc = Some(heard);
                c.hInstance = module;
                c.lpszClassName = class.as_ptr();
                RegisterClassW(&c);
                let window = CreateWindowExW(0, class.as_ptr(), class.as_ptr(), WS_OVERLAPPED, 0, 0, 0, 0, ptr::null_mut(), ptr::null_mut(), module, ptr::null());
                if window.is_null() {
                    return None;
                }
                let icon = Icon(window);
                put(window).then_some(icon)
            }
        }
    }

    impl Drop for Icon {
        fn drop(&mut self) {
            // SAFETY: the window made in `new`, on its thread
            unsafe {
                Shell_NotifyIconW(NIM_DELETE, &data(self.0));
                DestroyWindow(self.0);
            }
        }
    }
}

#[cfg(not(any(target_os = "macos", windows)))]
mod here {
    pub struct Icon;

    impl Icon {
        pub fn new() -> Option<Icon> {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn a_second_one_shows_the_first() {
        let dir = std::env::temp_dir().join(format!("korat-open-{}", std::process::id()));
        let shown = Arc::new(AtomicUsize::new(0));
        let n = shown.clone();
        assert!(!already_open(&dir, move || {
            n.fetch_add(1, Ordering::SeqCst);
        }));
        assert!(already_open(&dir, || {}));
        assert_eq!(shown.load(Ordering::SeqCst), 1);
        // (another build of it is another program, and what a crash left is nobody)
        let text = std::fs::read_to_string(dir.join("open")).unwrap();
        std::fs::write(dir.join("open"), text.replace(&build(), "/other 1")).unwrap();
        assert!(!already_open(&dir, || {}));
        std::fs::write(dir.join("open"), format!("1 0\n{}\n", build())).unwrap();
        assert!(!already_open(&dir, || {}));
        assert_eq!(shown.load(Ordering::SeqCst), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
