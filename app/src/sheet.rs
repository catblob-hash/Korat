//! The window's picture as the contents of a plain layer (macOS), over the `CAMetalLayer` that shows it otherwise and under the
//! native views. What a layer holds, where the views are and how large the window is all change on screen in one step, the one
//! transaction ([`crate::mac::at_once`]); a `CAMetalLayer`'s own pictures don't keep to that while its size changes, whatever
//! `presentsWithTransaction` says: every so often the window has nothing in it but the views.

use std::time::{Duration, Instant};

use fluent::gpu::{Gpu, LayerPicture};
use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2::{class, msg_send, msg_send_id};

use crate::mac::{Frame, Point, Size};

/// A picture is this much larger than the window at the most, so that few are made while the window's edge is dragged.
const STEP: u32 = 512;
/// The one on screen and the one drawn next, which is free once the display has gone over to the other: a frame waits for that, as
/// it waits for a drawable of a `CAMetalLayer`.
const PICTURES: usize = 2;
/// The longest such a wait, past which there is no display to wait for.
const LATE: Duration = Duration::from_millis(40);

pub struct Sheet {
    layer: Retained<AnyObject>,
    /// The one drawn last at the end.
    pictures: Vec<LayerPicture>,
    /// When one was last shown.
    shown: Option<Instant>,
    /// The time between two refreshes of the display the window is on. None: to be looked up.
    pub refresh: Option<Duration>,
}

impl Sheet {
    /// Over `metal`, the window's `CAMetalLayer`, with nothing in it. On the main thread.
    pub fn over(metal: *mut AnyObject) -> Option<Self> {
        // SAFETY: a CALayer made by its own constructor and given to the layer that holds `metal`, which is there as long as the
        // window's view is
        unsafe {
            let under: *mut AnyObject = (!metal.is_null()).then(|| msg_send![metal, superlayer])?;
            if under.is_null() {
                return None;
            }
            let layer: Retained<AnyObject> = msg_send_id![class!(CALayer), layer];
            let _: () = msg_send![&*layer, setOpaque: true];
            let _: () = msg_send![&*layer, setHidden: true];
            let _: () = msg_send![under, insertSublayer: &*layer, above: metal];
            Some(Self { layer, pictures: Vec::new(), shown: None, refresh: None })
        }
    }

    /// The picture to draw the next frame into, `size` of it, once the display is done with it. `wait`: there is a display, which
    /// takes no more frames than it has refreshes.
    pub fn next(&mut self, gpu: &Gpu, size: (u32, u32), wait: bool) -> Option<usize> {
        let large = |p: &LayerPicture| p.texture.width() >= size.0 && p.texture.height() >= size.1;
        self.pictures.retain(|p| large(p) || p.in_use());
        // (a little early: which refresh it is for is the wait below's to say)
        if let (true, Some(shown), Some(refresh)) = (wait, self.shown, self.refresh) {
            std::thread::sleep(refresh.mul_f32(0.9).saturating_sub(shown.elapsed()));
        }
        let since = Instant::now();
        loop {
            let there = self.pictures.iter().filter(|p| large(p)).count();
            // (waited for in vain: the one shown longest ago)
            let late = there >= PICTURES && (!wait || since.elapsed() > LATE);
            let picture = match self.pictures.iter().position(|p| large(p) && (late || !p.in_use())) {
                Some(free) => Some(self.pictures.remove(free)),
                None if there < PICTURES => Some(LayerPicture::new(gpu, size.0.next_multiple_of(STEP), size.1.next_multiple_of(STEP))?),
                None => None,
            };
            if let Some(picture) = picture {
                self.pictures.push(picture);
                return Some(self.pictures.len() - 1);
            }
            std::thread::sleep(Duration::from_micros(500));
        }
    }

    pub fn texture(&self, picture: usize) -> &wgpu::Texture {
        &self.pictures[picture].texture
    }

    /// Shows a picture that is drawn, `size` of it. Within [`crate::mac::at_once`].
    pub fn show(&mut self, picture: usize, size: (u32, u32), scale: f32) {
        self.shown = Some(Instant::now());
        let picture = &self.pictures[picture];
        let (width, height) = (f64::from(size.0), f64::from(size.1));
        let part = Frame(Point(0.0, 0.0), Size(width / f64::from(picture.texture.width()), height / f64::from(picture.texture.height())));
        let place = Frame(Point(0.0, 0.0), Size(width / f64::from(scale), height / f64::from(scale)));
        // SAFETY: a CALayer's public properties, on the main thread; it keeps the IOSurface
        unsafe {
            let _: () = msg_send![&*self.layer, setContents: picture.contents().cast::<AnyObject>()];
            let _: () = msg_send![&*self.layer, setContentsRect: part];
            let _: () = msg_send![&*self.layer, setFrame: place];
            let _: () = msg_send![&*self.layer, setHidden: false];
        }
    }

    /// Leaves the window to the `CAMetalLayer` under it.
    pub fn hide(&mut self) {
        // SAFETY: as in `show`
        unsafe {
            let _: () = msg_send![&*self.layer, setHidden: true];
            let _: () = msg_send![&*self.layer, setContents: std::ptr::null::<AnyObject>()];
        }
        self.pictures.clear();
    }
}
