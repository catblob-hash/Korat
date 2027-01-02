//! Pictures the system reads: those of formats this app has no reader for (HEIC photographs above all), and a video's first one, which the interface
//! gets, as only its frameworks play one.

use std::ffi::{CString, c_void};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use image::RgbaImage;

type Ref = *const c_void;

#[repr(C)]
struct Area {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    static kCFBooleanTrue: Ref;
    static kCFTypeDictionaryKeyCallBacks: [usize; 6];
    static kCFTypeDictionaryValueCallBacks: [usize; 5];
    fn CFDataCreate(allocator: Ref, bytes: *const u8, len: isize) -> Ref;
    fn CFNumberCreate(allocator: Ref, kind: isize, value: *const c_void) -> Ref;
    fn CFDictionaryCreate(allocator: Ref, keys: *const Ref, values: *const Ref, count: isize, of_keys: *const c_void, of_values: *const c_void) -> Ref;
    fn CFRelease(what: Ref);
}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGImageGetWidth(of: Ref) -> usize;
    fn CGImageGetHeight(of: Ref) -> usize;
    fn CGColorSpaceCreateWithName(name: Ref) -> Ref;
    static kCGColorSpaceSRGB: Ref;
    fn CGBitmapContextCreate(data: *mut c_void, w: usize, h: usize, bits: usize, stride: usize, space: Ref, info: u32) -> Ref;
    fn CGContextDrawImage(to: Ref, at: Area, image: Ref);
}

#[link(name = "ImageIO", kind = "framework")]
unsafe extern "C" {
    static kCGImageSourceCreateThumbnailFromImageAlways: Ref;
    static kCGImageSourceCreateThumbnailWithTransform: Ref;
    static kCGImageSourceThumbnailMaxPixelSize: Ref;
    fn CGImageSourceCreateWithData(data: Ref, options: Ref) -> Ref;
    fn CGImageSourceCreateThumbnailAtIndex(of: Ref, at: usize, options: Ref) -> Ref;
}

/// A picture as the system reads it, upright, its longer side at most `side`.
pub fn picture(bytes: &[u8], side: u32) -> Option<RgbaImage> {
    const INT: isize = 3;
    /// Eight bits a channel, the colours times the alpha, which is last.
    const TIMES_ALPHA: u32 = 1;
    // SAFETY: the system's own calls, with the types they take; each thing made is let go of once, and the context draws into `px`, which has the room and
    // outlives it
    unsafe {
        let data = CFDataCreate(std::ptr::null(), bytes.as_ptr(), bytes.len() as isize);
        if data.is_null() {
            return None;
        }
        let source = CGImageSourceCreateWithData(data, std::ptr::null());
        CFRelease(data);
        if source.is_null() {
            return None;
        }
        let most = side as i32;
        let size = CFNumberCreate(std::ptr::null(), INT, (&raw const most).cast());
        let keys = [kCGImageSourceCreateThumbnailFromImageAlways, kCGImageSourceCreateThumbnailWithTransform, kCGImageSourceThumbnailMaxPixelSize];
        let values = [kCFBooleanTrue, kCFBooleanTrue, size];
        let options = CFDictionaryCreate(std::ptr::null(), keys.as_ptr(), values.as_ptr(), 3, (&raw const kCFTypeDictionaryKeyCallBacks).cast(), (&raw const kCFTypeDictionaryValueCallBacks).cast());
        let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options);
        [source, size, options].into_iter().for_each(|r| CFRelease(r));
        if image.is_null() {
            return None;
        }
        let (w, h) = (CGImageGetWidth(image), CGImageGetHeight(image));
        let mut px = vec![0u8; w * h * 4];
        let space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        let to = CGBitmapContextCreate(px.as_mut_ptr().cast(), w, h, 8, w * 4, space, TIMES_ALPHA);
        CFRelease(space);
        if !to.is_null() {
            CGContextDrawImage(to, Area { x: 0.0, y: 0.0, w: w as f64, h: h as f64 }, image);
            CFRelease(to);
        }
        CFRelease(image);
        if to.is_null() {
            return None;
        }
        if !crate::resample::opaque(&px) {
            crate::resample::unpremultiply(&mut px);
        }
        RgbaImage::from_raw(w as u32, h as u32, px)
    }
}

/// A video's first picture.
pub fn poster(path: &Path, side: u32) -> Option<RgbaImage> {
    let host = super::HOST.get()?;
    let name = CString::new(path.to_str()?).ok()?;
    let (mut w, mut h) = (0u32, 0u32);
    let px = (host.poster)(name.as_ptr(), side, &mut w, &mut h);
    if px.is_null() {
        return None;
    }
    // SAFETY: the interface gives `w` by `h` pixels of four bytes, from `malloc`, to be freed here
    let own = unsafe {
        let own = std::slice::from_raw_parts(px, w as usize * h as usize * 4).to_vec();
        libc::free(px.cast());
        own
    };
    RgbaImage::from_raw(w, h, own)
}

/// A 3D file (or a motion) as it looks from there. The last one read is kept.
pub fn turned(path: &Path, yaw: f32, pitch: f32, zoom: f32, side: u32) -> Option<RgbaImage> {
    use crate::graph::Ty;
    use crate::look::Thing;
    static HELD: Mutex<Option<(PathBuf, Thing)>> = Mutex::new(None);
    let mut held = HELD.lock().unwrap_or_else(|p| p.into_inner());
    if held.as_ref().is_none_or(|h| h.0 != path) {
        let ty = crate::outputs::kind_of_file(path).unwrap_or(Ty::Mesh);
        *held = Some((path.to_owned(), Thing::load(ty, path).ok()?));
    }
    let (_, thing) = held.as_ref()?;
    Some(thing.draw(&crate::mesh::raster::View { yaw, pitch, zoom, ..Default::default() }, 0.0, side, side))
}
