//! macOS: what an input method types for a key without composing it first, the input method of a field that takes
//! Latin letters only ([`roman_only`]), and the window's own buttons in the app's bar ([`place_lights`]).
//!
//! Some Chinese input methods (WeChat's, for one) answer the comma key with "，", and the other punctuation keys
//! likewise, by inserting it straight: `insertText:` with no marked text before it. winit 0.30 takes an insertion for
//! a commit only when it ends marked text, so this one is dropped and the key arrives as a plain press carrying the
//! layout's ",".
//!
//! `install` wraps two methods of winit's view. While `keyDown:` runs, an `insertText:replacementRange:` of something
//! other than the key's own characters, with no marked text, is marked first: winit then commits it as it commits a
//! composition (`Ime::Commit`) and reports no press for the key. Everything else goes through untouched: a key that
//! types its own characters is a press as before, and insertions outside a key press (the character viewer,
//! dictation) stay dropped.

use std::cell::Cell;
use std::ffi::{CStr, c_char};
use std::sync::OnceLock;

use objc2::runtime::{AnyClass, AnyObject, Imp, Sel};
use objc2::{Encode, Encoding, class, msg_send, sel};

/// NSRange
#[repr(C)]
#[derive(Clone, Copy)]
struct Range {
    location: usize,
    length: usize,
}

// SAFETY: NSRange is two NSUIntegers under this name
unsafe impl Encode for Range {
    const ENCODING: Encoding = Encoding::Struct("_NSRange", &[usize::ENCODING, usize::ENCODING]);
}

/// NSNotFound: no range
const NOT_FOUND: usize = isize::MAX as usize;

type KeyDown = unsafe extern "C" fn(*mut AnyObject, Sel, *mut AnyObject);
type InsertText = unsafe extern "C" fn(*mut AnyObject, Sel, *mut AnyObject, Range);

static KEY_DOWN: OnceLock<KeyDown> = OnceLock::new();
static INSERT_TEXT: OnceLock<InsertText> = OnceLock::new();

thread_local! {
    /// The NSEvent `keyDown:` is running for (null outside it); the main thread's: views live there.
    static KEY_EVENT: Cell<*mut AnyObject> = const { Cell::new(std::ptr::null_mut()) };
}

/// CGPoint, CGSize, CGRect
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Point(pub f64, pub f64);
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Size(pub f64, pub f64);
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Frame(pub Point, pub Size);

// SAFETY: two CGFloats, two CGFloats, and the two of them, under these names
unsafe impl Encode for Point {
    const ENCODING: Encoding = Encoding::Struct("CGPoint", &[f64::ENCODING, f64::ENCODING]);
}
unsafe impl Encode for Size {
    const ENCODING: Encoding = Encoding::Struct("CGSize", &[f64::ENCODING, f64::ENCODING]);
}
unsafe impl Encode for Frame {
    const ENCODING: Encoding = Encoding::Struct("CGRect", &[Point::ENCODING, Size::ENCODING]);
}

/// The system's "Reduce motion" (in its Accessibility settings).
pub fn reduces_motion() -> bool {
    // SAFETY: a shared object that is always there, asked for a BOOL
    unsafe {
        let workspace: *mut AnyObject = msg_send![class!(NSWorkspace), sharedWorkspace];
        !workspace.is_null() && msg_send![workspace, accessibilityDisplayShouldReduceMotion]
    }
}

/// Whether the event the app is at is a trackpad's scroll going on by itself, the fingers having left it.
pub fn coasting() -> bool {
    /// NSEventTypeScrollWheel
    const SCROLL_WHEEL: usize = 22;
    // SAFETY: the app's shared object and the event it is handling, or nil; only a scroll event is asked for its momentum
    unsafe {
        let app: *mut AnyObject = msg_send![class!(NSApplication), sharedApplication];
        let event: *mut AnyObject = msg_send![app, currentEvent];
        if event.is_null() {
            return false;
        }
        let kind: usize = msg_send![event, type];
        kind == SCROLL_WHEEL && {
            let momentum: usize = msg_send![event, momentumPhase];
            momentum != 0
        }
    }
}

/// Whether the window is being resized by its edge. (`view`: winit's view; on the main thread.)
pub fn resizing(view: *mut AnyObject) -> bool {
    // SAFETY: winit's NSView, kept by its window, or nil, which answers NO
    !view.is_null() && unsafe { msg_send![view, inLiveResize] }
}

/// Runs `f`, the last step of a frame: native views put in their places, and the window's picture shown
/// ([`crate::sheet`]). All of it changes on screen at one refresh. On the main thread.
pub fn at_once<R>(f: impl FnOnce() -> R) -> R {
    // SAFETY: class methods without arguments or with a BOOL, on the main thread; `begin` has its `commit`
    unsafe {
        let ca = class!(CATransaction);
        let _: () = msg_send![ca, begin];
        let _: () = msg_send![ca, setDisableActions: true];
        let done = f();
        let _: () = msg_send![ca, commit];
        // While AppKit draws (the window is being resized), its own transaction is around this one, with the window's new
        // size in it: ours goes with that. Otherwise nothing would send this one off before the run loop turned again.
        let drawing: *mut AnyObject = msg_send![class!(NSGraphicsContext), currentContext];
        if drawing.is_null() {
            let _: () = msg_send![ca, flush];
        }
        done
    }
}

/// Gives the window another size, its top left corner where it is, once whatever runs now is done: as a step of its edge being
/// dragged. (`view`: winit's view; on the main thread.)
#[cfg(debug_assertions)]
pub fn resize_soon(view: *mut AnyObject, size: (f64, f64)) {
    unsafe extern "C" {
        static _dispatch_main_q: std::ffi::c_void;
        fn dispatch_async_f(queue: *const std::ffi::c_void, context: *mut std::ffi::c_void, work: extern "C" fn(*mut std::ffi::c_void));
    }
    extern "C" fn resize(context: *mut std::ffi::c_void) {
        // SAFETY: the box made below, once; AppKit's own calls, on the main thread, on a window that is there as long as its view is
        // in it
        unsafe {
            let (view, (width, height)) = *Box::from_raw(context.cast::<(*mut AnyObject, (f64, f64))>());
            let window: *mut AnyObject = msg_send![view, window];
            if !window.is_null() {
                let Frame(Point(left, bottom), Size(_, tall)) = msg_send![window, frame];
                let frame = Frame(Point(left, bottom + tall - height), Size(width, height));
                let _: () = msg_send![window, setFrame: frame, display: true];
            }
        }
    }
    // SAFETY: the main queue is there from the start, and runs `resize` once with the box
    unsafe { dispatch_async_f(&raw const _dispatch_main_q, Box::into_raw(Box::new((view, size))).cast(), resize) }
}

/// Where the pointer is in the window's content, from its top left corner: while something is dragged over the window from outside, no
/// event says so. (`view`: winit's view; on the main thread.)
pub fn pointer(view: *mut AnyObject) -> Option<(f32, f32)> {
    // SAFETY: `view` is the window's NSView, in its window; both answer in points
    unsafe {
        let window: *mut AnyObject = msg_send![view, window];
        if window.is_null() {
            return None;
        }
        let at: Point = msg_send![window, mouseLocationOutsideOfEventStream];
        let Point(x, y) = msg_send![view, convertPoint: at, fromView: std::ptr::null_mut::<AnyObject>()];
        let flipped: bool = msg_send![view, isFlipped];
        let Frame(_, Size(_, tall)) = msg_send![view, bounds];
        Some((x as f32, if flipped { y } else { tall - y } as f32))
    }
}

/// NSWindowStyleMaskFullScreen
const FULL_SCREEN: usize = 1 << 14;

/// Whether the window has a Space of its own, or is on its way there or back. (`view`: winit's view; on the main thread.)
pub fn full_screen(view: *mut AnyObject) -> bool {
    // SAFETY: winit's NSView, kept by its window; nil answers 0
    unsafe {
        let window: *mut AnyObject = msg_send![view, window];
        !window.is_null() && {
            let mask: usize = msg_send![window, styleMask];
            mask & FULL_SCREEN != 0
        }
    }
}

/// Puts the window's close, minimise and zoom buttons in the middle of the app's bar, `row` high, the first `left` in,
/// where they are not there yet: AppKit puts them back whenever it lays the title bar out again. Full screen keeps its
/// own. (`view`: winit's view; on the main thread.)
pub fn place_lights(view: *mut AnyObject, row: f64, left: f64) {
    const SPACING: f64 = 20.0;
    if view.is_null() {
        return;
    }
    // SAFETY: `view` is winit's NSView, kept by its window; these are its window's public methods and plain reads and
    // moves of the views its buttons are in, each checked for nil.
    unsafe {
        let window: *mut AnyObject = msg_send![view, window];
        if window.is_null() {
            return;
        }
        let mask: usize = msg_send![window, styleMask];
        if mask & FULL_SCREEN != 0 {
            return;
        }
        let buttons: [*mut AnyObject; 3] = [0usize, 1, 2].map(|kind| msg_send![window, standardWindowButton: kind]);
        if buttons.iter().any(|b| b.is_null()) {
            return;
        }
        let bar: *mut AnyObject = msg_send![buttons[0], superview];
        if bar.is_null() {
            return;
        }
        let holder: *mut AnyObject = msg_send![bar, superview];
        if holder.is_null() {
            return;
        }
        let Frame(_, Size(w, h)) = msg_send![window, frame];
        let Frame(Point(_, y), Size(hw, hh)) = msg_send![holder, frame];
        // (the buttons are in the title bar's view, in its holder: both cut them off unless they are as high as the bar)
        if (y, hw, hh) != (h - row, w, row) {
            let _: () = msg_send![holder, setFrame: Frame(Point(0.0, h - row), Size(w, row))];
            let _: () = msg_send![bar, setFrame: Frame(Point(0.0, 0.0), Size(w, row))];
        }
        for (i, button) in buttons.into_iter().enumerate() {
            let Frame(Point(x, y), Size(_, bh)) = msg_send![button, frame];
            let at = Point(left + SPACING * i as f64, ((row - bh) * 0.5).round());
            if (x, y) != (at.0, at.1) {
                let _: () = msg_send![button, setFrameOrigin: at];
            }
        }
    }
}

/// Wraps the two methods of winit's view. After the first window exists (its class is registered then); once.
pub fn install() {
    if KEY_DOWN.get().is_some() {
        return;
    }
    let Some(view) = AnyClass::get("WinitView") else { return };
    let (Some(key_down), Some(insert_text)) = (view.instance_method(sel!(keyDown:)), view.instance_method(sel!(insertText:replacementRange:))) else { return };
    // SAFETY: both are methods winit declares on its view with these signatures (an NSEvent; an NSString or
    // NSAttributedString and an NSRange), returning nothing; the wrappers below have the same ones and call the
    // originals, which are kept before the wrappers can run (all of this is on the main thread).
    unsafe {
        let _ = KEY_DOWN.set(std::mem::transmute::<Imp, KeyDown>(key_down.implementation()));
        let _ = INSERT_TEXT.set(std::mem::transmute::<Imp, InsertText>(insert_text.implementation()));
        key_down.set_implementation(std::mem::transmute::<KeyDown, Imp>(on_key_down));
        insert_text.set_implementation(std::mem::transmute::<InsertText, Imp>(on_insert_text));
    }
}

unsafe extern "C" fn on_key_down(this: *mut AnyObject, cmd: Sel, event: *mut AnyObject) {
    let outer = KEY_EVENT.replace(event);
    if let Some(original) = KEY_DOWN.get() {
        // SAFETY: the method this one stands in for, with the arguments it was called with
        unsafe { original(this, cmd, event) };
    }
    KEY_EVENT.set(outer);
}

unsafe extern "C" fn on_insert_text(this: *mut AnyObject, cmd: Sel, string: *mut AnyObject, replacement: Range) {
    let event = KEY_EVENT.get();
    if !event.is_null() && !string.is_null() {
        // SAFETY: `this` is winit's view, `event` the NSEvent its keyDown: is running for, `string` the NSString or
        // NSAttributedString AppKit hands to insertText:replacementRange:
        unsafe {
            let marked: bool = msg_send![this, hasMarkedText];
            let text = text_of(string).unwrap_or_default();
            let own = text_of(msg_send![event, characters]).unwrap_or_default();
            #[cfg(debug_assertions)]
            if std::env::var_os("KORAT_DEV_IME").is_some() {
                eprintln!("dev-ime: insertText {text:?} (the key's own {own:?}, marked text: {marked})");
            }
            // (after marked text winit commits it itself; a control character is the key's own)
            if !marked && text != own && !text.is_empty() && !text.chars().any(char::is_control) {
                let caret = Range { location: text.encode_utf16().count(), length: 0 };
                let _: () = msg_send![this, setMarkedText: string, selectedRange: caret, replacementRange: Range { location: NOT_FOUND, length: 0 }];
            }
        }
    }
    if let Some(original) = INSERT_TEXT.get() {
        // SAFETY: the method this one stands in for, with the arguments it was called with
        unsafe { original(this, cmd, string, replacement) };
    }
}

/// The characters of an NSString or an NSAttributedString (`None`: nil).
unsafe fn text_of(string: *mut AnyObject) -> Option<String> {
    if string.is_null() {
        return None;
    }
    // SAFETY: the caller's: `string` is one of the two; UTF8String's bytes live as long as it does, past this copy
    unsafe {
        let attributed: bool = msg_send![string, isKindOfClass: class!(NSAttributedString)];
        let plain: *mut AnyObject = if attributed { msg_send![string, string] } else { string };
        if plain.is_null() {
            return None;
        }
        let utf8: *const c_char = msg_send![plain, UTF8String];
        (!utf8.is_null()).then(|| CStr::from_ptr(utf8).to_string_lossy().into_owned())
    }
}

#[link(name = "AppKit", kind = "framework")]
unsafe extern "C" {
    static NSAllRomanInputSourcesLocaleIdentifier: *mut AnyObject;
}

/// While `on`, the window's input context has only the input sources of Latin letters (a field that takes a name a
/// program reads has focus): the one in use, a Chinese one say, gives way to one of them, as for a password field, and
/// comes back once `on` is over (`before` keeps it meanwhile). On the main thread.
pub fn roman_only(view: *mut AnyObject, on: bool, before: &mut Option<String>) {
    // SAFETY: `view` is the window's NSView; its input context takes an NSArray of locale identifiers or nil, and
    // answers its input sources as NSStrings
    unsafe {
        let context: *mut AnyObject = msg_send![view, inputContext];
        if context.is_null() {
            return;
        }
        let selected = |context: *mut AnyObject| text_of(msg_send![context, selectedKeyboardInputSource]);
        let select = |context: *mut AnyObject, id: &str| {
            let Ok(id) = std::ffi::CString::new(id) else { return };
            let id: *mut AnyObject = msg_send![class!(NSString), stringWithUTF8String: id.as_ptr()];
            if !id.is_null() {
                let _: () = msg_send![context, setSelectedKeyboardInputSource: id];
            }
        };
        if !on {
            let _: () = msg_send![context, setAllowedInputSourceLocales: std::ptr::null_mut::<AnyObject>()];
            if let Some(b) = before.take() {
                select(context, &b);
            }
            return;
        }
        *before = selected(context);
        let roman: *mut AnyObject = msg_send![class!(NSArray), arrayWithObject: NSAllRomanInputSourcesLocaleIdentifier];
        let _: () = msg_send![context, setAllowedInputSourceLocales: roman];
        // (the context's sources are the allowed ones now: the one in use, when it is not among them, gives way to the first)
        let sources: *mut AnyObject = msg_send![context, keyboardInputSources];
        let count: usize = if sources.is_null() { 0 } else { msg_send![sources, count] };
        let ids: Vec<String> = (0..count).filter_map(|i| text_of(msg_send![sources, objectAtIndex: i])).collect();
        match selected(context) {
            Some(now) if ids.contains(&now) => {}
            _ => {
                if let Some(first) = ids.first() {
                    select(context, first);
                }
            }
        }
        // (one that was Latin already: nothing to bring back)
        if before.as_ref().is_some_and(|b| ids.contains(b)) {
            *before = None;
        }
    }
}

/// The system's eyedropper, over the whole screen: the colour picked goes to `f`, in sRGB (none picked: `f` is not called). On the main thread.
pub fn sample_colour(f: Box<dyn Fn([u8; 3])>) {
    let picked = block2::RcBlock::new(move |colour: *mut AnyObject| {
        if colour.is_null() {
            return;
        }
        // SAFETY: an NSColor, which gives another in the colour space asked for or nil; that one has the three components
        let rgb: [f64; 3] = unsafe {
            let srgb: *mut AnyObject = msg_send![class!(NSColorSpace), sRGBColorSpace];
            let colour: *mut AnyObject = msg_send![colour, colorUsingColorSpace: srgb];
            if colour.is_null() {
                return;
            }
            [msg_send![colour, redComponent], msg_send![colour, greenComponent], msg_send![colour, blueComponent]]
        };
        f(rgb.map(|v| (v * 255.0).round().clamp(0.0, 255.0) as u8));
    });
    // SAFETY: a new NSColorSampler, which copies the block and keeps itself until it is done
    unsafe {
        let sampler: *mut AnyObject = msg_send![class!(NSColorSampler), new];
        let _: () = msg_send![sampler, showSamplerWithSelectionHandler: &*picked];
        let _: () = msg_send![sampler, release];
    }
}

/// Debug builds: keys pressed through an input method with no hands on the keyboard, to check the above.
///
///   KORAT_DEV_IME=com.tencent.inputmethod.wetype.pinyin:43,47,42 target/debug/korat
///
/// selects that input source (the one in use comes back after), hands the view a press of each key code (43 the comma
/// key, 47 the full stop, 42 the backslash) and leaves; every insertion, commit and typed text is printed. The
/// window has to be the one in front, or the input method is not asked. As checked on macOS 27: WeChat's input method
/// inserts "，" with no marked text (the case above); Apple's Pinyin gives the key itself the character.
///
///   KORAT_DEV_ROMAN=com.tencent.inputmethod.wetype.pinyin target/debug/korat
///
/// selects that source, then turns [`roman_only`] on and off, printing the source after each (checked on macOS 27:
/// WeChat's Pinyin, then ABC, then WeChat's Pinyin again).
#[cfg(debug_assertions)]
pub mod dev {
    use std::ffi::{CString, c_void};

    use objc2::rc::autoreleasepool;
    use objc2::runtime::AnyObject;
    use objc2::{Encoding, RefEncode, class, msg_send, sel};

    /// `KORAT_DEV_DRAW_UNSEEN`: winit's windows answer that they can be seen, whatever the window system says. wgpu asks
    /// the window, and hands out no frame to one that is covered, as one on another desktop Space is.
    pub fn always_seen() {
        unsafe extern "C" fn seen(_: *mut AnyObject, _: objc2::runtime::Sel) -> usize {
            // (NSWindowOcclusionStateVisible)
            1 << 1
        }
        let Some(class) = objc2::runtime::AnyClass::get("WinitWindow") else { return };
        // SAFETY: `occlusionState` takes nothing and answers an NSUInteger ("Q@:"), as `seen` does; added to winit's own
        // subclass, NSWindow's is left as it is.
        unsafe {
            let imp = std::mem::transmute::<unsafe extern "C" fn(*mut AnyObject, objc2::runtime::Sel) -> usize, unsafe extern "C" fn()>(seen);
            objc2::ffi::class_addMethod(class as *const objc2::runtime::AnyClass as *mut objc2::ffi::objc_class, sel!(occlusionState).as_ptr(), Some(imp), c"Q@:".as_ptr());
        }
    }

    /// CGEvent, as `eventWithCGEvent:` takes it
    #[repr(C)]
    pub struct CgEvent {
        _opaque: [u8; 0],
    }

    // SAFETY: a pointer to it is a CGEventRef
    unsafe impl RefEncode for CgEvent {
        const ENCODING_REF: Encoding = Encoding::Pointer(&Encoding::Struct("__CGEvent", &[]));
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGEventCreateKeyboardEvent(source: *const c_void, key: u16, down: bool) -> *mut CgEvent;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFRelease(cf: *const c_void);
    }

    /// The input source the view's input context has (`None`: no context). On the main thread.
    pub fn input_source(view: *mut AnyObject) -> Option<String> {
        // SAFETY: `view` is the window's NSView; its input context answers with an NSString or nil
        unsafe {
            let context: *mut AnyObject = msg_send![view, inputContext];
            if context.is_null() {
                return None;
            }
            super::text_of(msg_send![context, selectedKeyboardInputSource])
        }
    }

    /// On the main thread.
    pub fn select_input_source(view: *mut AnyObject, id: &str) {
        let Ok(id) = CString::new(id) else { return };
        // SAFETY: as above; the string is copied into an NSString
        unsafe {
            let context: *mut AnyObject = msg_send![view, inputContext];
            let id: *mut AnyObject = msg_send![class!(NSString), stringWithUTF8String: id.as_ptr()];
            if !context.is_null() && !id.is_null() {
                let _: () = msg_send![context, setSelectedKeyboardInputSource: id];
            }
        }
    }

    /// A press and a release of the key, handed to the view on the main thread as AppKit hands them: from its run
    /// loop, outside the window's event handlers. From another thread; waits for each.
    pub fn press(view: *mut AnyObject, key: u16) {
        for down in [true, false] {
            // SAFETY: the event is made here and lives until the view has seen it (the call waits)
            autoreleasepool(|_| unsafe {
                let cg = CGEventCreateKeyboardEvent(std::ptr::null(), key, down);
                if cg.is_null() {
                    return;
                }
                let event: *mut AnyObject = msg_send![class!(NSEvent), eventWithCGEvent: cg];
                if !event.is_null() {
                    let method = if down { sel!(keyDown:) } else { sel!(keyUp:) };
                    let _: () = msg_send![view, performSelectorOnMainThread: method, withObject: event, waitUntilDone: true];
                }
                CFRelease(cg.cast());
            });
        }
    }
}
