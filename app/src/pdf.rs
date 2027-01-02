//! The pages of a PDF as pictures: by macOS's own reader, elsewhere by poppler's `pdftoppm`.

use image::RgbaImage;

/// How fine a page is drawn: what models that read pages are given.
const DPI: f64 = 200.0;
/// The longest side a page gets (a poster's).
const LONGEST: f64 = 6000.0;
/// Pages at once: each is some 15 MB of pixels.
pub const MOST: usize = 100;

pub fn is(b: &[u8]) -> bool {
    b[..b.len().min(1024)].windows(5).any(|w| w == b"%PDF-")
}

/// The pages `which` says ("1-3, 8"; nothing: all), drawn.
pub fn pages(b: &[u8], which: &str) -> Result<Vec<RgbaImage>, String> {
    let doc = Doc::open(b)?;
    let n = doc.len();
    let list = chosen(which, n)?;
    if list.len() > MOST {
        return Err(format!("这个 PDF 有 {n} 页，一次最多 {MOST} 页：在「页」里写上要哪些"));
    }
    list.into_iter().map(|k| doc.page(k).ok_or_else(|| format!("PDF 的第 {k} 页画不出来"))).collect()
}

/// Its first page.
pub fn first(b: &[u8]) -> Result<RgbaImage, String> {
    pages(b, "1")?.pop().ok_or_else(|| "PDF 读不了".into())
}

/// Page numbers, from 1, in the order they are written in.
fn chosen(which: &str, n: usize) -> Result<Vec<usize>, String> {
    let mut v = Vec::new();
    for part in which.split([',', '，', '、', ' ']).map(str::trim).filter(|p| !p.is_empty()) {
        let ends = match part.split_once(['-', '–', '~']) {
            None => part.parse().ok().map(|k: usize| (k, k)),
            Some((a, b)) => match (a.trim(), b.trim()) {
                (a, "") => a.parse().ok().map(|a| (a, n)),
                ("", b) => b.parse().ok().map(|b| (1, b)),
                (a, b) => a.parse().ok().zip(b.parse().ok()),
            },
        };
        let (a, b) = ends.ok_or_else(|| format!("看不懂页码「{part}」：写成 1-3, 8 这样"))?;
        if a < 1 || a > b || b > n {
            return Err(format!("没有第 {part} 页：这个 PDF 有 {n} 页"));
        }
        v.extend(a..=b);
    }
    Ok(if v.is_empty() { (1..=n).collect() } else { v })
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
use mac::Doc;
#[cfg(any(target_os = "macos", target_os = "ios"))]
mod mac {
    use super::*;
    use std::ffi::c_void;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Rect {
        x: f64,
        y: f64,
        w: f64,
        h: f64,
    }

    type Ref = *const c_void;
    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFDataCreate(alloc: Ref, bytes: *const u8, len: isize) -> Ref;
        fn CFRelease(x: Ref);
    }
    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGDataProviderCreateWithCFData(data: Ref) -> Ref;
        fn CGPDFDocumentCreateWithProvider(p: Ref) -> Ref;
        fn CGPDFDocumentIsUnlocked(d: Ref) -> bool;
        fn CGPDFDocumentGetNumberOfPages(d: Ref) -> usize;
        fn CGPDFDocumentGetPage(d: Ref, n: usize) -> Ref;
        fn CGPDFPageGetBoxRect(p: Ref, which: i32) -> Rect;
        fn CGPDFPageGetRotationAngle(p: Ref) -> i32;
        fn CGColorSpaceCreateDeviceRGB() -> Ref;
        fn CGBitmapContextCreate(data: *mut c_void, w: usize, h: usize, bits: usize, row: usize, space: Ref, info: u32) -> Ref;
        fn CGContextSetRGBFillColor(c: Ref, r: f64, g: f64, b: f64, a: f64);
        fn CGContextFillRect(c: Ref, r: Rect);
        fn CGContextSetInterpolationQuality(c: Ref, q: i32);
        fn CGContextScaleCTM(c: Ref, x: f64, y: f64);
        fn CGContextTranslateCTM(c: Ref, x: f64, y: f64);
        fn CGContextRotateCTM(c: Ref, by: f64);
        fn CGContextClipToRect(c: Ref, r: Rect);
        fn CGContextDrawPDFPage(c: Ref, p: Ref);
    }

    /// Released with it.
    struct Held(Ref);
    impl Held {
        fn of(x: Ref) -> Option<Held> {
            (!x.is_null()).then(|| Held(x))
        }
    }
    impl Drop for Held {
        fn drop(&mut self) {
            unsafe { CFRelease(self.0) }
        }
    }

    pub struct Doc(Held);

    impl Doc {
        pub fn open(b: &[u8]) -> Result<Doc, String> {
            let doc = unsafe {
                Held::of(CFDataCreate(std::ptr::null(), b.as_ptr(), b.len() as isize)).and_then(|d| Held::of(CGDataProviderCreateWithCFData(d.0))).and_then(|p| Held::of(CGPDFDocumentCreateWithProvider(p.0)))
            };
            let doc = doc.ok_or("PDF 读不了")?;
            if !unsafe { CGPDFDocumentIsUnlocked(doc.0) } {
                return Err("PDF 有密码，读不了".into());
            }
            Ok(Doc(doc))
        }

        pub fn len(&self) -> usize {
            unsafe { CGPDFDocumentGetNumberOfPages(self.0.0) }
        }

        pub fn page(&self, k: usize) -> Option<RgbaImage> {
            unsafe {
                let page = CGPDFDocumentGetPage(self.0.0, k);
                if page.is_null() {
                    return None;
                }
                // (the crop box: what a reader shows)
                let r = CGPDFPageGetBoxRect(page, 1);
                let turn = CGPDFPageGetRotationAngle(page).rem_euclid(360);
                let (w, h) = if turn % 180 == 90 { (r.h, r.w) } else { (r.w, r.h) };
                if !(w >= 1.0 && h >= 1.0) {
                    return None;
                }
                let k = (DPI / 72.0).min(LONGEST / w.max(h));
                let (pw, ph) = ((w * k).round().max(1.0) as usize, (h * k).round().max(1.0) as usize);
                let mut px = vec![255u8; pw * ph * 4];
                {
                    let space = Held::of(CGColorSpaceCreateDeviceRGB())?;
                    // (R, G, B and a byte that is not used)
                    let c = Held::of(CGBitmapContextCreate(px.as_mut_ptr().cast(), pw, ph, 8, pw * 4, space.0, 5))?;
                    let c = c.0;
                    CGContextSetRGBFillColor(c, 1.0, 1.0, 1.0, 1.0);
                    CGContextFillRect(c, Rect { x: 0.0, y: 0.0, w: pw as f64, h: ph as f64 });
                    CGContextSetInterpolationQuality(c, 3);
                    CGContextScaleCTM(c, pw as f64 / w, ph as f64 / h);
                    // (turned clockwise, its lower left corner at the origin again)
                    match turn {
                        90 => CGContextTranslateCTM(c, 0.0, h),
                        180 => CGContextTranslateCTM(c, w, h),
                        270 => CGContextTranslateCTM(c, w, 0.0),
                        _ => {}
                    }
                    CGContextRotateCTM(c, -f64::from(turn).to_radians());
                    CGContextTranslateCTM(c, -r.x, -r.y);
                    CGContextClipToRect(c, r);
                    CGContextDrawPDFPage(c, page);
                }
                px.chunks_exact_mut(4).for_each(|p| p[3] = 255);
                RgbaImage::from_raw(pw as u32, ph as u32, px)
            }
        }
    }
}

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
use poppler::Doc;
#[cfg(not(any(target_os = "macos", target_os = "ios")))]
mod poppler {
    use super::*;
    use std::path::PathBuf;

    pub struct Doc {
        dir: crate::decode::Dir,
        draws: PathBuf,
        n: usize,
    }

    impl Doc {
        pub fn open(b: &[u8]) -> Result<Doc, String> {
            let find = |name: &str| {
                let name = if cfg!(windows) { format!("{name}.exe") } else { name.to_owned() };
                std::env::var_os("PATH").and_then(|p| std::env::split_paths(&p).map(|d| d.join(&name)).find(|p| p.is_file()))
            };
            let (Some(draws), Some(says)) = (find("pdftoppm"), find("pdfinfo")) else {
                return Err("这里没有读 PDF 的程序：装上 poppler（pdftoppm）再试".into());
            };
            let dir = crate::decode::Dir::new().ok_or("PDF 读不了")?;
            let file = dir.0.join("in.pdf");
            std::fs::write(&file, b).map_err(|e| e.to_string())?;
            let said = crate::proc::command(says).arg(&file).output().map_err(|e| e.to_string())?;
            let said = String::from_utf8_lossy(&said.stdout).into_owned();
            let n = said.lines().find_map(|l| l.strip_prefix("Pages:")).and_then(|n| n.trim().parse().ok()).ok_or("PDF 读不了")?;
            Ok(Doc { dir, draws, n })
        }

        pub fn len(&self) -> usize {
            self.n
        }

        pub fn page(&self, k: usize) -> Option<RgbaImage> {
            let (to, k) = (self.dir.0.join("page"), k.to_string());
            let mut c = crate::proc::command(&self.draws);
            c.args(["-png", "-singlefile", "-cropbox", "-r", &DPI.to_string(), "-f", &k, "-l", &k]).arg(self.dir.0.join("in.pdf")).arg(&to);
            let img = crate::decode::done(&mut c).then(|| crate::decode::png(&to.with_extension("png")))??;
            let side = img.width().max(img.height());
            let to = |v: u32| (f64::from(v) * LONGEST / f64::from(side)).round() as u32;
            Some(if f64::from(side) > LONGEST { image::imageops::resize(&img, to(img.width()), to(img.height()), image::imageops::FilterType::Triangle) } else { img })
        }
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// A PDF of pages this large (points), each with a black square at its lower left corner, then turned clockwise by so
    /// many degrees.
    pub fn small(sizes: &[(u32, u32, u32)]) -> Vec<u8> {
        let mut objects = vec!["<< /Type /Catalog /Pages 2 0 R >>".to_owned()];
        let kids: Vec<String> = (0..sizes.len()).map(|i| format!("{} 0 R", 4 + i)).collect();
        objects.push(format!("<< /Type /Pages /Count {} /Kids [{}] >>", sizes.len(), kids.join(" ")));
        let draw = "0 0 0 rg 0 0 18 18 re f";
        objects.push(format!("<< /Length {} >>\nstream\n{draw}\nendstream", draw.len()));
        objects.extend(sizes.iter().map(|(w, h, turn)| format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w} {h}] /Rotate {turn} /Contents 3 0 R /Resources << >> >>")));
        let mut out = b"%PDF-1.4\n".to_vec();
        let mut at = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            at.push(out.len());
            out.extend(format!("{} 0 obj\n{o}\nendobj\n", i + 1).bytes());
        }
        let xref = out.len();
        out.extend(format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).bytes());
        out.extend(at.iter().flat_map(|a| format!("{a:010} 00000 n \n").into_bytes()));
        out.extend(format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", objects.len() + 1).bytes());
        out
    }

    #[test]
    fn page_numbers() {
        assert_eq!(chosen("", 3), Ok(vec![1, 2, 3]));
        assert_eq!(chosen("2", 3), Ok(vec![2]));
        assert_eq!(chosen(" 3，1-2, 5-", 6), Ok(vec![3, 1, 2, 5, 6]));
        assert_eq!(chosen("-2", 6), Ok(vec![1, 2]));
        for bad in ["0", "4", "2-1", "x", "1-9", "--"] {
            assert!(chosen(bad, 3).is_err(), "{bad}");
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn pages_as_a_reader_shows_them() {
        let b = small(&[(72, 144, 0), (72, 144, 90), (216, 72, 0), (72, 144, 180), (72, 144, 270)]);
        assert!(is(&b) && !is(b"%PNG"));
        let v = pages(&b, "").unwrap();
        // (200 dots an inch; the turned one lies on its side)
        assert_eq!(v.iter().map(|p| p.dimensions()).collect::<Vec<_>>(), [(200, 400), (400, 200), (600, 200), (200, 400), (400, 200)]);
        let at = |p: &RgbaImage, x: u32, y: u32| p.get_pixel(x, y).0;
        let (ink, paper) = ([0, 0, 0, 255], [255, 255, 255, 255]);
        assert_eq!((at(&v[0], 10, 390), at(&v[0], 10, 10), at(&v[0], 190, 390)), (ink, paper, paper));
        // (a quarter clockwise: the lower left corner is the upper left one)
        assert_eq!((at(&v[1], 10, 10), at(&v[1], 10, 190), at(&v[1], 390, 10)), (ink, paper, paper));
        assert_eq!((at(&v[3], 190, 10), at(&v[3], 10, 390), at(&v[4], 390, 190), at(&v[4], 10, 10)), (ink, paper, ink, paper));
        assert_eq!(pages(&b, "3, 1").unwrap().iter().map(|p| p.dimensions()).collect::<Vec<_>>(), [(600, 200), (200, 400)]);
        assert_eq!(crate::decode::decode(&b).unwrap().dimensions(), (200, 400));
        assert!(pages(&b, "6").is_err() && pages(b"%PDF-1.4\nno", "").is_err());
        let long = small(&vec![(10, 10, 0); MOST + 1]);
        assert!(pages(&long, "").is_err());
        assert_eq!(pages(&long, "2-4").unwrap().len(), 3);
    }
}
