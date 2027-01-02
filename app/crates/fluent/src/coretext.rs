//! Glyphs drawn by Core Text, for the one font whose outlines only the system reads: PingFang's have been in a table of Apple's own (`hvgl`)
//! since iOS 18, where there is no other copy of it. Its characters, widths and features are in the usual tables, so words are still put
//! together as every other font's are; only a glyph's picture comes from here.

use std::ffi::c_void;
use std::path::Path;

use swash::FontRef;

type Ref = *const c_void;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Point {
    x: f64,
    y: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Area {
    at: Point,
    size: Point,
}

#[repr(C)]
struct Matrix {
    a: f64,
    b: f64,
    c: f64,
    d: f64,
    tx: f64,
    ty: f64,
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    static kCFTypeDictionaryKeyCallBacks: [usize; 6];
    static kCFTypeDictionaryValueCallBacks: [usize; 5];
    fn CFURLCreateFromFileSystemRepresentation(allocator: Ref, path: *const u8, len: isize, folder: bool) -> Ref;
    fn CFArrayGetCount(of: Ref) -> isize;
    fn CFArrayGetValueAtIndex(of: Ref, at: isize) -> Ref;
    fn CFNumberCreate(allocator: Ref, kind: isize, value: *const c_void) -> Ref;
    fn CFDictionaryCreate(allocator: Ref, keys: *const Ref, values: *const Ref, count: isize, of_keys: *const c_void, of_values: *const c_void) -> Ref;
    fn CFRetain(what: Ref) -> Ref;
    fn CFRelease(what: Ref);
}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGBitmapContextCreate(data: *mut c_void, w: usize, h: usize, bits: usize, stride: usize, space: Ref, info: u32) -> Ref;
    fn CGContextSetShouldSubpixelPositionFonts(to: Ref, on: bool);
    fn CGContextSetAllowsFontSubpixelQuantization(to: Ref, on: bool);
    fn CGContextSetShouldSubpixelQuantizeFonts(to: Ref, on: bool);
    fn CGContextSetShouldSmoothFonts(to: Ref, on: bool);
}

#[link(name = "CoreText", kind = "framework")]
unsafe extern "C" {
    static kCTFontVariationAttribute: Ref;
    fn CTFontManagerCreateFontDescriptorsFromURL(url: Ref) -> Ref;
    fn CTFontDescriptorCreateCopyWithAttributes(of: Ref, with: Ref) -> Ref;
    fn CTFontCreateWithFontDescriptor(of: Ref, size: f64, matrix: *const Matrix) -> Ref;
    fn CTFontGetGlyphsForCharacters(font: Ref, chars: *const u16, glyphs: *mut u16, count: isize) -> bool;
    fn CTFontGetBoundingRectsForGlyphs(font: Ref, orientation: u32, glyphs: *const u16, rects: *mut Area, count: isize) -> Area;
    fn CTFontDrawGlyphs(font: Ref, glyphs: *const u16, at: *const Point, count: usize, to: Ref);
}

/// The table such outlines are in.
pub const TABLE: &[u8; 4] = b"hvgl";

struct Font(Ref);

/// One face of a font file, as Core Text knows it.
struct Source(Ref);

// SAFETY: a font descriptor does not change once it is made, and may be read from any thread
unsafe impl Send for Source {}
// SAFETY: a font does not change once it is made, and may be used from any thread
unsafe impl Send for Font {}

impl Source {
    /// Face `index` of the file.
    fn open(path: &Path, index: usize) -> Option<Source> {
        let path = path.to_str()?;
        // SAFETY: Core Foundation's and Core Text's own calls, with the types they take; what they make is let go of here, but for the face
        unsafe {
            let url = CFURLCreateFromFileSystemRepresentation(std::ptr::null(), path.as_ptr(), path.len() as isize, false);
            if url.is_null() {
                return None;
            }
            let all = CTFontManagerCreateFontDescriptorsFromURL(url);
            CFRelease(url);
            if all.is_null() {
                return None;
            }
            let one = (index < CFArrayGetCount(all) as usize).then(|| Source(CFRetain(CFArrayGetValueAtIndex(all, index as isize))));
            CFRelease(all);
            one
        }
    }

    fn font(&self, px: f32, semibold: bool, italic: bool) -> Option<Font> {
        /// `wght`, as a number
        const WEIGHT: i32 = i32::from_be_bytes(*b"wght");
        const INT: isize = 3;
        const DOUBLE: isize = 13;
        // SAFETY: as above; the dictionaries keep what is put into them
        unsafe {
            let (axis, to) = (WEIGHT, if semibold { 600.0f64 } else { 400.0 });
            let (key, value) = (CFNumberCreate(std::ptr::null(), INT, (&raw const axis).cast()), CFNumberCreate(std::ptr::null(), DOUBLE, (&raw const to).cast()));
            let dictionary = |key: Ref, value: Ref| CFDictionaryCreate(std::ptr::null(), &key, &value, 1, (&raw const kCFTypeDictionaryKeyCallBacks).cast(), (&raw const kCFTypeDictionaryValueCallBacks).cast());
            let weight = dictionary(key, value);
            let with = dictionary(kCTFontVariationAttribute, weight);
            let one = CTFontDescriptorCreateCopyWithAttributes(self.0, with);
            [key, value, weight, with].into_iter().for_each(|r| CFRelease(r));
            let lean = Matrix { a: 1.0, b: 0.0, c: 12f64.to_radians().tan(), d: 1.0, tx: 0.0, ty: 0.0 };
            let font = CTFontCreateWithFontDescriptor(one, f64::from(px), if italic { &lean } else { std::ptr::null() });
            CFRelease(one);
            (!font.is_null()).then_some(Font(font))
        }
    }
}

impl Drop for Source {
    fn drop(&mut self) {
        // SAFETY: kept in `open`, let go of once
        unsafe { CFRelease(self.0) }
    }
}

impl Drop for Font {
    fn drop(&mut self) {
        // SAFETY: made in `font`, let go of once
        unsafe { CFRelease(self.0) }
    }
}

/// A glyph's picture: how much of each pixel it covers, and where it lies from the glyph's origin (`top`: up from the baseline).
#[derive(Default)]
pub struct Picture {
    pub px: Vec<u8>,
    pub w: u32,
    pub h: u32,
    pub left: i32,
    pub top: i32,
}

/// A face the system draws, and the fonts last drawn with, by their size (in eighths of a pixel), weight and slant.
pub struct Drawer {
    source: Source,
    fonts: Vec<((u16, bool, bool), Font)>,
}

/// More sizes than a frame shows.
const KEPT: usize = 24;

impl Drawer {
    /// For face `index` of a file, whose glyphs the system has under the same numbers as `font` says.
    pub fn open(path: &Path, index: usize, font: &FontRef<'_>) -> Option<Drawer> {
        const SOME: [char; 6] = ['节', '采', '样', '，', '（', '図'];
        let source = Source::open(path, index)?;
        let own = source.font(16.0, false, false)?;
        let map = font.charmap();
        let same = SOME.iter().all(|c| {
            let (code, mut gid) = (*c as u16, 0u16);
            // SAFETY: one character, room for one glyph
            unsafe { CTFontGetGlyphsForCharacters(own.0, &code, &mut gid, 1) && gid != 0 && gid == map.map(*c) }
        });
        same.then(|| Drawer { source, fonts: Vec::new() })
    }

    /// Glyph `gid` at `size_q` eighths of a pixel, `shift` of a pixel to the right.
    pub fn draw(&mut self, gid: u16, size_q: u16, semibold: bool, italic: bool, shift: f32, into: &mut Picture) -> bool {
        let key = (size_q, semibold, italic);
        let at = match self.fonts.iter().position(|(k, _)| *k == key) {
            Some(at) => at,
            None => {
                let Some(font) = self.source.font(f32::from(size_q) / 8.0, semibold, italic) else { return false };
                if self.fonts.len() >= KEPT {
                    self.fonts.remove(0);
                }
                self.fonts.push((key, font));
                self.fonts.len() - 1
            }
        };
        let font = &self.fonts[at].1;
        // SAFETY: one glyph, a rectangle for it; the context draws into `px`, which has a byte for each of its pixels and outlives it
        unsafe {
            let mut r = Area::default();
            CTFontGetBoundingRectsForGlyphs(font.0, 0, &gid, &mut r, 1);
            if !(r.size.x > 0.0 && r.size.y > 0.0) {
                return false;
            }
            let x = f64::from(shift);
            let (left, right) = ((r.at.x + x).floor() - 1.0, (r.at.x + r.size.x + x).ceil() + 1.0);
            let (bottom, top) = (r.at.y.floor() - 1.0, (r.at.y + r.size.y).ceil() + 1.0);
            let (w, h) = ((right - left) as usize, (top - bottom) as usize);
            if w > 2048 || h > 2048 {
                return false;
            }
            into.px.clear();
            into.px.resize(w * h, 0);
            const ALPHA_ONLY: u32 = 7;
            let to = CGBitmapContextCreate(into.px.as_mut_ptr().cast(), w, h, 8, w, std::ptr::null(), ALPHA_ONLY);
            if to.is_null() {
                return false;
            }
            CGContextSetShouldSmoothFonts(to, false);
            CGContextSetShouldSubpixelPositionFonts(to, true);
            CGContextSetAllowsFontSubpixelQuantization(to, false);
            CGContextSetShouldSubpixelQuantizeFonts(to, false);
            CTFontDrawGlyphs(font.0, &gid, &Point { x: x - left, y: -bottom }, 1, to);
            CFRelease(to);
            (into.w, into.h, into.left, into.top) = (w as u32, h as u32, left as i32, top as i32);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Mac has the same file, in a place of its own.
    #[test]
    fn pingfang_is_drawn_by_the_system() {
        let path = Path::new("/System/Library/PrivateFrameworks/FontServices.framework/Versions/A/Resources/Reserved/PingFangUI.ttc");
        let Ok(data) = std::fs::read(path) else { return };
        let all = swash::FontDataRef::new(&data).unwrap();
        let font = all.fonts().next().unwrap();
        let (mut d, mut p) = (Drawer::open(path, 0, &font).unwrap(), Picture::default());
        let ink = |p: &Picture| p.px.iter().map(|v| u32::from(*v)).sum::<u32>();
        assert!(d.draw(font.charmap().map('节'), 24 * 8, false, false, 0.0, &mut p));
        let light = ink(&p);
        assert!((18..=28).contains(&p.w) && (18..=28).contains(&p.h) && light > 20_000, "{} x {}, {light}", p.w, p.h);
        assert!(d.draw(font.charmap().map('节'), 24 * 8, true, false, 0.0, &mut p) && ink(&p) > light);
        // (a space has no picture)
        assert!(!d.draw(font.charmap().map(' '), 24 * 8, false, false, 0.0, &mut p));
    }
}
