//! macOS: what an input method types for a key without composing it first.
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

/// Debug builds: keys pressed through an input method with no hands on the keyboard, to check the above.
///
///   KORAT_DEV_IME=com.tencent.inputmethod.wetype.pinyin:43,47,42 target/debug/korat
///
/// selects that input source (the one in use comes back after), hands the view a press of each key code (43 the comma
/// key, 47 the full stop, 42 the backslash) and leaves; every insertion, commit and typed text is printed. The
/// window has to be the one in front, or the input method is not asked. As checked on macOS 27: WeChat's input method
/// inserts "，" with no marked text (the case above); Apple's Pinyin gives the key itself the character.
#[cfg(debug_assertions)]
pub mod dev {
    use std::ffi::{CString, c_void};

    use objc2::rc::autoreleasepool;
    use objc2::runtime::AnyObject;
    use objc2::{Encoding, RefEncode, class, msg_send, sel};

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
