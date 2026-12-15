//! ComfyUI's model-free image and mask nodes that the canvas did not have yet (nodes.py, nodes_mask, nodes_compositing,
//! nodes_morphology, nodes_canny, nodes_images, nodes_post_processing, nodes_text_overlay and the image ones of
//! nodes_dataset), ported. Pictures are worked on as floats 0…1 as ComfyUI's tensors; a picture with no see-through pixel is
//! ComfyUI's 3-channel one (its alpha is left alone), else the 4-channel one. Python's rounding (half to even) is kept
//! where sizes are worked out.

use std::path::{Path, PathBuf};
use std::process::Stdio;

use image::{GrayImage, Luma, Rgba, RgbaImage};
use serde_json::Value;

use super::local::{Dirs, LocalOut, Nums, cyc, ffmpeg, image_out, images_at, mask_out, masks_at, num_of, parse_color, picture, str_of, texts_at, via_rgba};
use super::more::{growing, node};
use super::{Data, Def, Op, Params, Src, Ty, W, slot_of};
use crate::ops;

const IMG: &str = "图像";
const MASK: &str = "遮罩";

pub const MORPH_OPS: &[&str] = &["腐蚀", "膨胀", "开运算", "闭运算", "梯度", "黑帽", "顶帽"];
pub const DITHERS: &[&str] = &["不抖动", "Floyd-Steinberg", "Bayer 2", "Bayer 4", "Bayer 8", "Bayer 16"];
pub const TRANSFERS: &[&str] = &["Reinhard（Lab）", "MKL（Lab）", "直方图", "小波"];
pub const STATS: &[&str] = &["逐帧", "整体", "按某一帧"];
pub const PORTER_DUFF: &[&str] = &["ADD", "CLEAR", "DARKEN", "DST", "DST_ATOP", "DST_IN", "DST_OUT", "DST_OVER", "LIGHTEN", "MULTIPLY", "OVERLAY", "SCREEN", "SRC", "SRC_ATOP", "SRC_IN", "SRC_OUT", "SRC_OVER", "XOR"];
pub const PAD_TYPES: &[&str] = &["按像素", "按倍数放大", "补到倍数"];
pub const PAD_STYLES: &[&str] = &["颜色", "镜像"];
pub const WHITE_BLACK: &[&str] = &["白", "黑"];
pub const SPACES: &[&str] = &["sRGB", "HDR", "HDR ACEScct", "HDR LogC3", "HDR PQ", "linear", "linear ACEScg"];
pub const ANIM_FORMATS: &[&str] = &["webp", "png"];
pub const WEBP_METHODS: &[&str] = &["默认", "最快", "最慢"];
pub const POSITIONS: &[&str] = &["上", "下"];
pub const ALIGNS: &[&str] = &["左", "中", "右"];
pub const SAVE_MODES: &[&str] = &["覆盖", "递增"];
const NUMBERED: [&str; 8] = ["遮罩1", "遮罩2", "遮罩3", "遮罩4", "遮罩5", "遮罩6", "遮罩7", "遮罩8"];

fn int(key: &'static str, label: &'static str, min: f64, max: f64, def: f64) -> W {
    W::Int { key, label, min, max, step: 1.0, def }
}

fn float(key: &'static str, label: &'static str, min: f64, max: f64, step: f64, def: f64) -> W {
    W::Float { key, label, min, max, step, def }
}

fn combo(key: &'static str, label: &'static str, choices: &'static [&'static str]) -> W {
    W::Combo { key, label, src: Src::Fixed(choices), def: choices[0] }
}

fn combo_at(key: &'static str, label: &'static str, choices: &'static [&'static str], def: &'static str) -> W {
    W::Combo { key, label, src: Src::Fixed(choices), def }
}

fn toggle(key: &'static str, label: &'static str, def: bool) -> W {
    W::Toggle { key, label, def }
}

fn color(key: &'static str, label: &'static str) -> W {
    W::Text { key, label, multiline: false }
}

pub fn defs(v: &mut Vec<Def>) {
    use Ty::{Image as I, Mask as M, Text as T};
    let i = || vec![slot_of(IMG, I)];
    let m = || vec![slot_of(MASK, M)];
    let seed = || W::Int { key: "seed", label: "种子", min: 0.0, max: super::SEED_MAX, step: 1.0, def: 0.0 };
    // ---- filters
    v.push(node(Op::ImgInvert, "invert-image", "反色", IMG, "", i(), i(), vec![]));
    v.push(node(Op::ImgBlur, "blur", "模糊", IMG, "高斯模糊（ComfyUI 的 Blur：sigma 按半径算）", i(), i(), vec![int("blur_radius", "半径", 1.0, 31.0, 1.0), float("sigma", "sigma", 0.1, 10.0, 0.1, 1.0)]));
    v.push(node(Op::ImgSharpen, "sharpen", "锐化", IMG, "", i(), i(), vec![int("sharpen_radius", "半径", 1.0, 31.0, 1.0), float("sigma", "sigma", 0.1, 10.0, 0.01, 1.0), float("alpha", "强度", 0.0, 5.0, 0.01, 1.0)]));
    v.push(node(Op::Quantize, "quantize", "减色", IMG, "减到这么多种颜色（中位切分），可抖动", i(), i(), vec![int("colors", "颜色数", 1.0, 256.0, 256.0), combo("dither", "抖动", DITHERS)]));
    v.push(Def {
        when: vec![("target_index", "source_stats", &["按某一帧"])],
        ..node(
            Op::ColorTransfer,
            "color-transfer",
            "颜色迁移",
            IMG,
            "把图像的颜色调成参考图的",
            vec![slot_of(IMG, I), slot_of("参考", I)],
            i(),
            vec![combo("method", "方法", TRANSFERS), combo("source_stats", "统计", STATS), int("target_index", "第几帧", 0.0, 10000.0, 0.0), float("strength", "强度", 0.0, 10.0, 0.01, 1.0)],
        )
    });
    v.push(node(Op::Morphology, "morphology", "形态学", IMG, "", i(), i(), vec![combo("operation", "操作", MORPH_OPS), int("kernel_size", "核大小", 3.0, 999.0, 3.0)]));
    v.push(node(Op::Canny, "canny", "边缘检测", IMG, "Canny：白的是边", i(), i(), vec![float("low_threshold", "低阈值", 0.01, 0.99, 0.01, 0.4), float("high_threshold", "高阈值", 0.01, 0.99, 0.01, 0.8)]));
    v.push(node(Op::AddNoise, "add-noise", "加噪点", IMG, "", i(), i(), vec![seed(), float("strength", "强度", 0.0, 1.0, 0.01, 0.5)]));
    // ---- colour
    v.push(node(Op::RgbToYuv, "rgb-to-yuv", "RGB 转 YUV", IMG, "拆成 Y、U、V 三张灰图", i(), vec![slot_of("Y", I), slot_of("U", I), slot_of("V", I)], vec![]));
    v.push(node(Op::YuvToRgb, "yuv-to-rgb", "YUV 转 RGB", IMG, "", vec![slot_of("Y", I), slot_of("U", I), slot_of("V", I)], i(), vec![]));
    v.push(node(Op::SdrToHdr, "sdr-to-hdr", "SDR 转 HDR", IMG, "扩展成 Rec.2020 HLG（Lottes）", i(), i(), vec![float("target_luminance", "目标亮度（尼特）", 0.0, 10000.0, 1.0, 650.0)]));
    v.push(node(Op::ColorSpace, "color-space", "转换色彩空间", IMG, "", i(), i(), vec![combo("source", "从", SPACES), combo("destination", "到", SPACES)]));
    // ---- alpha and channels
    v.push(node(Op::SplitAlpha, "split-alpha", "分离透明度", IMG, "不透明的图和遮罩（透明处为白）", i(), vec![slot_of(IMG, I), slot_of(MASK, M)], vec![]));
    v.push(node(Op::JoinAlpha, "join-alpha", "合上透明度", IMG, "遮罩白的地方变透明", vec![slot_of(IMG, I), slot_of(MASK, M)], i(), vec![]));
    v.push(node(Op::SplitChannels, "split-channels", "分离通道", IMG, "", i(), vec![slot_of("红", I), slot_of("绿", I), slot_of("蓝", I), slot_of("透明度", M)], vec![]));
    v.push(Def {
        width: 280.0,
        ..node(
            Op::PorterDuff,
            "porter-duff",
            "Porter-Duff 合成",
            IMG,
            "按透明度合成两张图（遮罩白的地方透明）",
            vec![slot_of("源", I), slot_of("源遮罩", M), slot_of("目标", I), slot_of("目标遮罩", M)],
            vec![slot_of(IMG, I), slot_of(MASK, M)],
            vec![combo_at("mode", "模式", PORTER_DUFF, "DST")],
        )
    });
    // ---- size and shape
    v.push(node(
        Op::ResizePad,
        "resize-pad",
        "缩放并补边",
        IMG,
        "比例不变缩进框里，空的地方补白或黑",
        i(),
        i(),
        vec![int("target_width", "宽度", 1.0, 16384.0, 512.0), int("target_height", "高度", 1.0, 16384.0, 512.0), combo("padding_color", "补", WHITE_BLACK), combo_at("interpolation", "缩放方法", &ops::METHODS, "area")],
    ));
    v.push(Def {
        when: vec![
            ("left", "padding_type", &["按像素"]),
            ("top", "padding_type", &["按像素"]),
            ("right", "padding_type", &["按像素"]),
            ("bottom", "padding_type", &["按像素"]),
            ("multiplier", "padding_type", &["按倍数放大"]),
            ("multiple", "padding_type", &["补到倍数"]),
            ("color", "padding_style", &["颜色"]),
            ("feathering", "padding_style", &["颜色"]),
        ],
        ..node(
            Op::PadImage,
            "pad-image",
            "补边",
            IMG,
            "四边补上颜色或镜像",
            i(),
            i(),
            vec![
                combo("padding_type", "补法", PAD_TYPES),
                int("left", "左", 0.0, 16384.0, 0.0),
                int("top", "上", 0.0, 16384.0, 0.0),
                int("right", "右", 0.0, 16384.0, 0.0),
                int("bottom", "下", 0.0, 16384.0, 0.0),
                float("multiplier", "倍数", 1.0, 8.0, 0.01, 1.0),
                int("multiple", "补到几的倍数", 1.0, 16384.0, 32.0),
                combo("padding_style", "补上", PAD_STYLES),
                color("color", "颜色"),
                int("feathering", "羽化", 0.0, 16384.0, 0.0),
            ],
        )
    });
    v.push(node(
        Op::CropToMask,
        "crop-to-mask",
        "按遮罩裁剪",
        IMG,
        "裁出遮罩框住的部分，背景填色，缩放到宽 × 高",
        vec![slot_of(IMG, I), slot_of(MASK, M)],
        i(),
        vec![
            W::Int { key: "width", label: "宽度", min: 64.0, max: 4096.0, step: 8.0, def: 1024.0 },
            W::Int { key: "height", label: "高度", min: 64.0, max: 4096.0, step: 8.0, def: 1024.0 },
            float("pad_factor", "留边倍数", 1.0, 2.0, 0.01, 1.0),
            int("grow_mask", "扩展遮罩", -32.0, 32.0, 0.0),
            color("background", "背景"),
        ],
    ));
    v.push(node(Op::CenterCrop, "center-crop", "居中裁剪", IMG, "从中间裁出宽 × 高（大于图时不补）", i(), i(), vec![int("width", "宽度", 1.0, 8192.0, 512.0), int("height", "高度", 1.0, 8192.0, 512.0)]));
    v.push(node(Op::RandomCrop, "random-crop", "随机裁剪", IMG, "随机位置裁出宽 × 高", i(), i(), vec![int("width", "宽度", 1.0, 8192.0, 512.0), int("height", "高度", 1.0, 8192.0, 512.0), seed()]));
    v.push(node(
        Op::TileSplit,
        "tile-split",
        "切成图块",
        IMG,
        "切成有重叠的图块，一块一项",
        i(),
        vec![slot_of("图块", I)],
        vec![int("tile_width", "块宽", 64.0, 16384.0, 1024.0), int("tile_height", "块高", 64.0, 16384.0, 1024.0), int("overlap", "重叠", 0.0, 4096.0, 128.0)],
    ));
    v.push(node(
        Op::TileMerge,
        "tile-merge",
        "图块拼回",
        IMG,
        "按「切成图块」的切法拼回一张，重叠处平滑过渡",
        vec![slot_of("图块", I)],
        i(),
        vec![int("final_width", "宽度", 64.0, 32768.0, 1024.0), int("final_height", "高度", 64.0, 32768.0, 1024.0), int("overlap", "重叠", 0.0, 4096.0, 128.0)],
    ));
    // ---- lists
    v.push(node(Op::RepeatImage, "repeat-image", "重复图像", IMG, "整串重复几遍", i(), i(), vec![int("amount", "遍数", 1.0, 4096.0, 1.0)]));
    v.push(node(
        Op::ImageGrid,
        "image-grid",
        "拼成网格",
        IMG,
        "",
        i(),
        i(),
        vec![int("columns", "列数", 1.0, 20.0, 4.0), int("cell_width", "格宽", 32.0, 2048.0, 256.0), int("cell_height", "格高", 32.0, 2048.0, 256.0), int("padding", "间距", 0.0, 50.0, 4.0)],
    ));
    v.push(node(Op::ShuffleImages, "shuffle", "打乱顺序", super::more::TOOLS, "一串打乱，接了文本就跟着一起打乱", vec![super::slot_any("列表"), opt_slot("文本", T)], vec![super::slot_any("列表"), slot_of("文本", T)], vec![seed()]));
    v.push(node(Op::Dedup, "dedup-images", "去掉重复图", IMG, "看起来差不多的只留第一张", i(), i(), vec![float("similarity_threshold", "相似度", 0.0, 1.0, 0.01, 0.95)]));
    // ---- text, files
    v.push(Def {
        width: 280.0,
        ..node(
            Op::TextOverlay,
            "text-overlay",
            "叠加文字",
            IMG,
            "字号是图高的百分比，放不下会缩小",
            vec![slot_of(IMG, I)],
            i(),
            vec![
                W::Text { key: "text", label: "文字", multiline: true },
                float("font_size", "字号 %", 0.5, 50.0, 0.5, 5.0),
                color("font_color", "颜色"),
                combo("position", "位置", POSITIONS),
                combo("align", "对齐", ALIGNS),
                toggle("outline", "描边", true),
            ],
        )
    });
    v.push(Def {
        preview: true,
        output_node: true,
        when: vec![("lossless", "format", &["webp"]), ("quality", "format", &["webp"]), ("webp_method", "format", &["webp"]), ("compress_level", "format", &["png"])],
        ..node(
            Op::SaveAnimated,
            "save-animated",
            "保存动图",
            IMG,
            "一串图存成一个动图（WebP 要 ffmpeg）",
            i(),
            vec![],
            vec![
                W::Text { key: "prefix", label: "文件名前缀", multiline: false },
                combo("format", "格式", ANIM_FORMATS),
                float("fps", "帧率", 0.01, 1000.0, 0.01, 6.0),
                toggle("lossless", "无损", true),
                int("quality", "质量", 0.0, 100.0, 80.0),
                combo("webp_method", "压缩", WEBP_METHODS),
                int("compress_level", "压缩级别", 0.0, 9.0, 4.0),
            ],
        )
    });
    v.push(node(Op::LoadFolder, "load-folder", "读文件夹", IMG, "输入文件夹里这个子文件夹的图，同名 .txt 是它的文本", vec![], vec![slot_of(IMG, I), slot_of("文本", T)], vec![W::Combo { key: "folder", label: "文件夹", src: Src::Folders, def: "" }]));
    v.push(Def {
        output_node: true,
        ..node(
            Op::SaveFolder,
            "save-folder",
            "存到文件夹",
            IMG,
            "存进输出文件夹里的这个子文件夹，接了文本就存成同名 .txt",
            vec![slot_of(IMG, I), opt_slot("文本", T)],
            vec![],
            vec![W::Text { key: "folder_name", label: "文件夹", multiline: false }, W::Text { key: "filename_prefix", label: "文件名前缀", multiline: false }, combo("mode", "已有时", SAVE_MODES)],
        )
    });
    // ---- masks
    v.push(node(Op::ColorToMask, "color-to-mask", "颜色转遮罩", MASK, "正好是这个颜色的地方为白", i(), m(), vec![color("color", "颜色")]));
    v.push(node(Op::CropMask, "crop-mask", "裁剪遮罩", MASK, "", m(), m(), vec![int("x", "X", 0.0, 16384.0, 0.0), int("y", "Y", 0.0, 16384.0, 0.0), int("width", "宽度", 1.0, 16384.0, 512.0), int("height", "高度", 1.0, 16384.0, 512.0)]));
    v.push(node(
        Op::FeatherMask,
        "feather-mask",
        "边缘渐隐",
        MASK,
        "从四边往里渐变到原样",
        m(),
        m(),
        vec![int("left", "左", 0.0, 16384.0, 0.0), int("top", "上", 0.0, 16384.0, 0.0), int("right", "右", 0.0, 16384.0, 0.0), int("bottom", "下", 0.0, 16384.0, 0.0)],
    ));
    v.push(node(Op::MaskBatch, "mask-batch", "合成遮罩串", MASK, "几串遮罩接成一串，大小都按第一个", growing(&NUMBERED, M, true), m(), vec![]));
}

fn opt_slot(name: &'static str, ty: Ty) -> super::SlotDef {
    super::SlotDef { optional: true, ..slot_of(name, ty) }
}

/// Default texts of these nodes' widgets.
pub fn default_text(key: &str) -> Option<&'static str> {
    Some(match key {
        "folder_name" => "dataset",
        "filename_prefix" => "image",
        "background" => "#000000",
        "font_color" => "#ffffff",
        _ => return None,
    })
}

pub fn icon(op: Op) -> Option<&'static str> {
    Some(match op {
        Op::ImgInvert | Op::ImgBlur | Op::ImgSharpen | Op::Quantize | Op::Morphology | Op::AddNoise => "SlidersHorizontal",
        Op::Canny => "ScanSearch",
        Op::ColorTransfer | Op::RgbToYuv | Op::YuvToRgb | Op::SdrToHdr | Op::ColorSpace | Op::SplitChannels => "Palette",
        Op::SplitAlpha | Op::JoinAlpha | Op::PorterDuff | Op::TileSplit | Op::TileMerge => "Blocks",
        Op::ResizePad | Op::PadImage => "Maximize",
        Op::CropToMask | Op::CenterCrop | Op::RandomCrop | Op::CropMask => "Scan",
        Op::ImageGrid => "Images",
        Op::RepeatImage => "CopyPlus",
        Op::ShuffleImages => "RefreshCw",
        Op::Dedup => "Filter",
        Op::TextOverlay => "TextCursorInput",
        Op::SaveAnimated | Op::SaveFolder => "Download",
        Op::LoadFolder => "FolderOpen",
        Op::ColorToMask | Op::FeatherMask | Op::MaskBatch => "Square",
        _ => return None,
    })
}

// ---------------------------------------------------------------- floats

/// A picture as floats 0…1, `c` channels a pixel (3: it has no see-through pixel; 4: it has).
#[derive(Clone, Debug, PartialEq)]
pub struct F {
    pub w: usize,
    pub h: usize,
    pub c: usize,
    pub d: Vec<f32>,
}

impl F {
    pub fn of(img: &RgbaImage) -> F {
        let opaque = img.pixels().all(|p| p[3] == 255);
        F::with(img, if opaque { 3 } else { 4 })
    }
    pub fn with(img: &RgbaImage, c: usize) -> F {
        let (w, h) = (img.width() as usize, img.height() as usize);
        let mut d = Vec::with_capacity(w * h * c);
        for p in img.pixels() {
            d.extend(p.0[..c].iter().map(|v| *v as f32 / 255.0));
        }
        F { w, h, c, d }
    }
    pub fn new(w: usize, h: usize, c: usize, v: f32) -> F {
        F { w, h, c, d: vec![v; w * h * c] }
    }
    pub fn at(&self, x: usize, y: usize, ch: usize) -> f32 {
        self.d[(y * self.w + x) * self.c + ch]
    }
    pub fn set(&mut self, x: usize, y: usize, ch: usize, v: f32) {
        self.d[(y * self.w + x) * self.c + ch] = v;
    }
    /// Back to a picture: clamped, rounded (3 channels: opaque).
    pub fn img(&self) -> RgbaImage {
        let u = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        RgbaImage::from_fn(self.w as u32, self.h as u32, |x, y| {
            let i = (y as usize * self.w + x as usize) * self.c;
            match self.c {
                1 => Rgba([u(self.d[i]), u(self.d[i]), u(self.d[i]), 255]),
                3 => Rgba([u(self.d[i]), u(self.d[i + 1]), u(self.d[i + 2]), 255]),
                _ => Rgba([u(self.d[i]), u(self.d[i + 1]), u(self.d[i + 2]), u(self.d[i + 3])]),
            }
        })
    }
    /// One channel as a plane.
    pub fn plane(&self, ch: usize) -> Vec<f32> {
        self.d.iter().skip(ch).step_by(self.c).copied().collect()
    }
    pub fn from_planes(w: usize, h: usize, planes: &[Vec<f32>]) -> F {
        let c = planes.len();
        let mut d = vec![0.0; w * h * c];
        for (ch, p) in planes.iter().enumerate() {
            for (i, v) in p.iter().enumerate() {
                d[i * c + ch] = *v;
            }
        }
        F { w, h, c, d }
    }
}

pub fn mask_f(m: &GrayImage) -> Vec<f32> {
    m.as_raw().iter().map(|v| *v as f32 / 255.0).collect()
}

pub fn mask_of(w: usize, h: usize, v: &[f32]) -> GrayImage {
    GrayImage::from_raw(w as u32, h as u32, v.iter().map(|x| (x.clamp(0.0, 1.0) * 255.0).round() as u8).collect()).unwrap_or_else(|| GrayImage::new(1, 1))
}

/// A grey picture of a plane (each of R, G, B the value).
pub fn grey_img(w: usize, h: usize, p: &[f32]) -> RgbaImage {
    F::from_planes(w, h, &[p.to_vec(), p.to_vec(), p.to_vec()]).img()
}

/// torch's "reflect" padding: an index outside 0..n mirrored without repeating the edge.
fn reflect(i: i64, n: usize) -> usize {
    let n = n as i64;
    if n == 1 {
        return 0;
    }
    let period = 2 * (n - 1);
    let m = i.rem_euclid(period);
    (if m < n { m } else { period - m }) as usize
}

/// A separable filter over each plane of `f` (taps centred, border by `edge`).
fn separable(f: &F, taps: &[f32], chans: usize, edge: fn(i64, usize) -> usize) -> F {
    let r = (taps.len() / 2) as i64;
    let (w, h, c) = (f.w, f.h, f.c);
    let mut tmp = vec![0f32; f.d.len()];
    for y in 0..h {
        for x in 0..w {
            for ch in 0..c {
                if ch >= chans {
                    tmp[(y * w + x) * c + ch] = f.at(x, y, ch);
                    continue;
                }
                let mut s = 0.0;
                for (k, t) in taps.iter().enumerate() {
                    s += t * f.at(edge(x as i64 + k as i64 - r, w), y, ch);
                }
                tmp[(y * w + x) * c + ch] = s;
            }
        }
    }
    let mut out = F { w, h, c, d: vec![0.0; f.d.len()] };
    for y in 0..h {
        for x in 0..w {
            for ch in 0..c {
                let i = (y * w + x) * c + ch;
                if ch >= chans {
                    out.d[i] = tmp[i];
                    continue;
                }
                let mut s = 0.0;
                for (k, t) in taps.iter().enumerate() {
                    s += t * tmp[(edge(y as i64 + k as i64 - r, h) * w + x) * c + ch];
                }
                out.d[i] = s;
            }
        }
    }
    out
}

/// ComfyUI's gaussian_kernel, one axis: `ks` taps on -1…1 (not pixels), summing to 1.
fn gauss_1d(ks: usize, sigma: f32) -> Vec<f32> {
    let g: Vec<f32> = (0..ks).map(|i| if ks == 1 { 0.0 } else { -1.0 + 2.0 * i as f32 / (ks - 1) as f32 }).map(|x| (-(x * x) / (2.0 * sigma * sigma)).exp()).collect();
    let s: f32 = g.iter().sum();
    g.into_iter().map(|v| v / s).collect()
}

/// Image Blur: what every channel (alpha too) is through the gaussian, mirrored at the edges.
pub fn blur(f: &F, radius: usize, sigma: f32) -> F {
    separable(f, &gauss_1d(2 * radius + 1, sigma), f.c, reflect)
}

/// Image Sharpen: (1 + A)·x − A·blur(x), A = alpha·10, clamped.
pub fn sharpen(f: &F, radius: usize, sigma: f32, alpha: f32) -> F {
    let b = blur(f, radius, sigma);
    let a = alpha * 10.0;
    F { d: f.d.iter().zip(&b.d).map(|(x, bl)| ((1.0 + a) * x - a * bl).clamp(0.0, 1.0)).collect(), ..f.clone() }
}

// ---------------------------------------------------------------- random numbers

/// numpy's legacy RandomState (MT19937), for the nodes that draw as ComfyUI's do.
pub struct Mt {
    mt: [u32; 624],
    i: usize,
}

impl Mt {
    pub fn new(seed: u64) -> Mt {
        // (ComfyUI seeds with seed % (2**32 - 1))
        let s = (seed % 0xFFFF_FFFF) as u32;
        let mut mt = [0u32; 624];
        mt[0] = s;
        for i in 1..624 {
            mt[i] = 1_812_433_253u32.wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_add(i as u32);
        }
        Mt { mt, i: 624 }
    }
    pub fn next_u32(&mut self) -> u32 {
        if self.i >= 624 {
            for k in 0..624 {
                let y = (self.mt[k] & 0x8000_0000) | (self.mt[(k + 1) % 624] & 0x7fff_ffff);
                let mut v = self.mt[(k + 397) % 624] ^ (y >> 1);
                if y & 1 != 0 {
                    v ^= 0x9908_b0df;
                }
                self.mt[k] = v;
            }
            self.i = 0;
        }
        let mut y = self.mt[self.i];
        self.i += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }
    /// A whole number 0..=max (numpy's masked rejection).
    pub fn interval(&mut self, max: u32) -> u32 {
        if max == 0 {
            return 0;
        }
        let mut mask = max;
        for s in [1, 2, 4, 8, 16] {
            mask |= mask >> s;
        }
        loop {
            let v = self.next_u32() & mask;
            if v <= max {
                return v;
            }
        }
    }
    /// `randint(0, n)`.
    pub fn randint(&mut self, n: u32) -> u32 {
        self.interval(n.saturating_sub(1))
    }
    /// `permutation(n)`.
    pub fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut a: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = self.interval(i as u32) as usize;
            a.swap(i, j);
        }
        a
    }
    /// A normal number (Box–Muller on 53-bit uniforms).
    pub fn gauss(&mut self) -> f64 {
        let u = |m: &mut Mt| {
            let a = (m.next_u32() >> 5) as f64;
            let b = (m.next_u32() >> 6) as f64;
            (a * 67_108_864.0 + b) / 9_007_199_254_740_992.0
        };
        let (u1, u2) = (u(self).max(1e-300), u(self));
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

// ---------------------------------------------------------------- run

fn out(outs: Vec<Option<Data>>) -> Result<LocalOut, String> {
    Ok(LocalOut { outs, shown: Vec::new(), texts: Vec::new() })
}

pub fn run(op: Op, nums: &Nums, ins: &[Option<Data>], dirs: &Dirs) -> Option<Result<LocalOut, String>> {
    if icon(op).is_none() {
        return None;
    }
    Some(run_op(op, nums, ins, dirs))
}

fn run_op(op: Op, nums: &Nums, ins: &[Option<Data>], dirs: &Dirs) -> Result<LocalOut, String> {
    let need_images = |i: usize, what: &str| images_at(ins, i).filter(|v| !v.is_empty()).ok_or_else(|| format!("少{what}"));
    let need_masks = |i: usize, what: &str| masks_at(ins, i).filter(|v| !v.is_empty()).ok_or_else(|| format!("少{what}"));
    let p0 = nums.params(0);
    let s = |p: &Params, k: &str| str_of(p, k);
    let u = |p: &Params, k: &str| num_of(p, k).max(0.0) as usize;
    // (one picture in, one out, item by item with the numbers)
    let each = |f: &dyn Fn(&RgbaImage, &Params) -> Result<RgbaImage, String>| -> Result<LocalOut, String> {
        let imgs = need_images(0, "一张图")?;
        let v = (0..imgs.len().max(nums.len())).map(|k| f(cyc(&imgs, k), &nums.params(k))).collect::<Result<Vec<_>, _>>()?;
        out(vec![image_out(v)])
    };
    match op {
        Op::ImgInvert => each(&|img, _| {
            let mut o = img.clone();
            for p in o.pixels_mut() {
                for c in 0..3 {
                    p[c] = 255 - p[c];
                }
            }
            Ok(o)
        }),
        Op::ImgBlur => each(&|img, p| Ok(blur(&F::of(img), u(p, "blur_radius").max(1), num_of(p, "sigma").max(0.01) as f32).img())),
        Op::ImgSharpen => each(&|img, p| Ok(sharpen(&F::of(img), u(p, "sharpen_radius").max(1), num_of(p, "sigma").max(0.01) as f32, num_of(p, "alpha") as f32).img())),
        Op::Quantize => each(&|img, p| Ok(quantize(img, u(p, "colors").clamp(1, 256), DITHERS.iter().position(|d| *d == s(p, "dither")).unwrap_or(0)))),
        Op::ColorTransfer => {
            let target = need_images(0, "图像")?;
            let refs = need_images(1, "参考图")?;
            let method = TRANSFERS.iter().position(|m| *m == s(&p0, "method")).unwrap_or(0);
            let stats = STATS.iter().position(|m| *m == s(&p0, "source_stats")).unwrap_or(0);
            out(vec![image_out(color_transfer(&target, &refs, method, stats, u(&p0, "target_index"), num_of(&p0, "strength") as f32))])
        }
        Op::Morphology => each(&|img, p| Ok(morphology(&F::of(img), MORPH_OPS.iter().position(|m| *m == s(p, "operation")).unwrap_or(0), u(p, "kernel_size").max(1)).img())),
        Op::Canny => each(&|img, p| {
            let f = F::of(img);
            let e = canny(&f, num_of(p, "low_threshold") as f32, num_of(p, "high_threshold") as f32);
            Ok(grey_img(f.w, f.h, &e))
        }),
        Op::AddNoise => {
            let imgs = need_images(0, "一张图")?;
            let n = imgs.len().max(nums.len());
            // (one draw for the whole run, item after item, as one tensor of noise)
            let mut rng = Mt::new(num_of(&p0, "seed").max(0.0) as u64);
            let v = (0..n)
                .map(|k| {
                    let p = nums.params(k);
                    let mut f = F::with(cyc(&imgs, k), 4);
                    let st = num_of(&p, "strength") as f32;
                    for (i, x) in f.d.iter_mut().enumerate() {
                        let g = rng.gauss() as f32;
                        if i % 4 != 3 {
                            *x = (*x + st * g).clamp(0.0, 1.0);
                        }
                    }
                    f.img()
                })
                .collect();
            out(vec![image_out(v)])
        }
        Op::RgbToYuv => {
            let imgs = need_images(0, "一张图")?;
            let mut planes: [Vec<RgbaImage>; 3] = Default::default();
            for img in &imgs {
                let f = F::with(img, 4);
                let (r, g, b) = (f.plane(0), f.plane(1), f.plane(2));
                let y: Vec<f32> = (0..r.len()).map(|i| 0.299 * r[i] + 0.587 * g[i] + 0.114 * b[i]).collect();
                let cb: Vec<f32> = (0..r.len()).map(|i| (b[i] - y[i]) * 0.564 + 0.5).collect();
                let cr: Vec<f32> = (0..r.len()).map(|i| (r[i] - y[i]) * 0.713 + 0.5).collect();
                for (k, p) in [y, cb, cr].iter().enumerate() {
                    planes[k].push(grey_img(f.w, f.h, p));
                }
            }
            let [y, cb, cr] = planes;
            out(vec![image_out(y), image_out(cb), image_out(cr)])
        }
        Op::YuvToRgb => {
            let (y, cb, cr) = (need_images(0, "Y")?, need_images(1, "U")?, need_images(2, "V")?);
            let n = y.len().max(cb.len()).max(cr.len());
            let v = (0..n)
                .map(|k| {
                    let mean = |img: &RgbaImage| {
                        let f = F::with(img, 3);
                        (0..f.w * f.h).map(|i| (f.d[i * 3] + f.d[i * 3 + 1] + f.d[i * 3 + 2]) / 3.0).collect::<Vec<f32>>()
                    };
                    let (a, b, c) = (cyc(&y, k), cyc(&cb, k), cyc(&cr, k));
                    if a.dimensions() != b.dimensions() || a.dimensions() != c.dimensions() {
                        return Err("Y、U、V 要一样大".to_string());
                    }
                    let (py, pu, pv) = (mean(a), mean(b), mean(c));
                    let (w, h) = (a.width() as usize, a.height() as usize);
                    let r: Vec<f32> = (0..w * h).map(|i| py[i] + 1.403 * (pv[i] - 0.5)).collect();
                    let g: Vec<f32> = (0..w * h).map(|i| py[i] - 0.714 * (pv[i] - 0.5) - 0.344 * (pu[i] - 0.5)).collect();
                    let bl: Vec<f32> = (0..w * h).map(|i| py[i] + 1.773 * (pu[i] - 0.5)).collect();
                    Ok(F::from_planes(w, h, &[r, g, bl]).img())
                })
                .collect::<Result<Vec<_>, _>>()?;
            out(vec![image_out(v)])
        }
        Op::SdrToHdr => each(&|img, p| Ok(sdr_to_hdr(&F::of(img), num_of(p, "target_luminance") as f32).img())),
        Op::ColorSpace => each(&|img, p| color_space(&F::of(img), &s(p, "source"), &s(p, "destination")).map(|f| f.img())),
        Op::SplitAlpha => {
            let imgs = need_images(0, "一张图")?;
            let rgb = imgs.iter().map(|i| F::with(i, 3).img()).collect();
            let m = imgs.iter().map(|i| GrayImage::from_fn(i.width(), i.height(), |x, y| Luma([255 - i[(x, y)][3]]))).collect();
            out(vec![image_out(rgb), mask_out(m)])
        }
        Op::JoinAlpha => {
            let imgs = need_images(0, "一张图")?;
            let masks = need_masks(1, "遮罩")?;
            let n = imgs.len().max(masks.len());
            let v = (0..n)
                .map(|k| {
                    let img = cyc(&imgs, k);
                    let m = resize_mask(cyc(&masks, k), img.width(), img.height(), false);
                    let mut o = img.clone();
                    for (x, y, p) in o.enumerate_pixels_mut() {
                        p[3] = 255 - m[(x, y)][0];
                    }
                    o
                })
                .collect();
            out(vec![image_out(v)])
        }
        Op::SplitChannels => {
            let imgs = need_images(0, "一张图")?;
            let chan = |c: usize| imgs.iter().map(|i| RgbaImage::from_fn(i.width(), i.height(), |x, y| Rgba([i[(x, y)][c], i[(x, y)][c], i[(x, y)][c], 255]))).collect::<Vec<_>>();
            let alpha = imgs.iter().map(|i| GrayImage::from_fn(i.width(), i.height(), |x, y| Luma([255 - i[(x, y)][3]]))).collect();
            out(vec![image_out(chan(0)), image_out(chan(1)), image_out(chan(2)), mask_out(alpha)])
        }
        Op::PorterDuff => {
            let (src, sa, dst, da) = (need_images(0, "源图")?, need_masks(1, "源遮罩")?, need_images(2, "目标图")?, need_masks(3, "目标遮罩")?);
            let mode = PORTER_DUFF.iter().position(|m| *m == s(&p0, "mode")).unwrap_or(3);
            // (as ComfyUI: the shortest of the four decides how many)
            let n = src.len().min(sa.len()).min(dst.len()).min(da.len());
            let (mut oi, mut om) = (Vec::new(), Vec::new());
            for k in 0..n {
                let (i, m) = porter_duff(&src[k], &sa[k], &dst[k], &da[k], mode);
                oi.push(i);
                om.push(m);
            }
            out(vec![image_out(oi), mask_out(om)])
        }
        Op::ResizePad => each(&|img, p| {
            let (tw, th) = (u(p, "target_width").max(1), u(p, "target_height").max(1));
            let (w, h) = (img.width() as f64, img.height() as f64);
            let sc = (tw as f64 / w).min(th as f64 / h);
            let (nw, nh) = (((w * sc) as u32).max(1), ((h * sc) as u32).max(1));
            let r = ops::scale(img, ops::method(&s(p, "interpolation")), nw, nh, false);
            let v = if s(p, "padding_color") == "黑" { 0 } else { 255 };
            let mut o = RgbaImage::from_pixel(tw as u32, th as u32, Rgba([v, v, v, v]));
            image::imageops::replace(&mut o, &r, ((tw as u32 - nw) / 2) as i64, ((th as u32 - nh) / 2) as i64);
            Ok(o)
        }),
        Op::PadImage => each(&|img, p| pad_image(img, p)),
        Op::CropToMask => {
            let imgs = need_images(0, "一张图")?;
            let masks = need_masks(1, "遮罩")?;
            if masks.len() != 1 && masks.len() != imgs.len() {
                return Err(format!("遮罩有 {} 个，图有 {} 张：要一样多或只有一个遮罩", masks.len(), imgs.len()));
            }
            let bg = parse_color(&s(&p0, "background")).unwrap_or([0, 0, 0]);
            let v = (0..imgs.len().max(nums.len()))
                .map(|k| {
                    let p = nums.params(k);
                    let img = cyc(&imgs, k);
                    let m = resize_mask(cyc(&masks, k), img.width(), img.height(), false);
                    crop_to_mask(img, &m, u(&p, "width").max(1), u(&p, "height").max(1), num_of(&p, "pad_factor") as f32, num_of(&p, "grow_mask") as i32, bg)
                })
                .collect();
            out(vec![image_out(v)])
        }
        Op::CenterCrop => each(&|img, p| {
            let (w, h) = img.dimensions();
            let (cw, ch) = (u(p, "width").max(1) as u32, u(p, "height").max(1) as u32);
            let (l, t) = (w.saturating_sub(cw) / 2, h.saturating_sub(ch) / 2);
            Ok(image::imageops::crop_imm(img, l, t, cw.min(w - l), ch.min(h - t)).to_image())
        }),
        Op::RandomCrop => each(&|img, p| {
            let (w, h) = img.dimensions();
            let (cw, ch) = (u(p, "width").max(1) as u32, u(p, "height").max(1) as u32);
            // (seeded anew for each picture: the same size gets the same place, as ComfyUI's)
            let mut rng = Mt::new(num_of(p, "seed").max(0.0) as u64);
            let (ml, mt) = (w.saturating_sub(cw), h.saturating_sub(ch));
            let l = if ml > 0 { rng.randint(ml + 1) } else { 0 };
            let t = if mt > 0 { rng.randint(mt + 1) } else { 0 };
            Ok(image::imageops::crop_imm(img, l, t, cw.min(w - l), ch.min(h - t)).to_image())
        }),
        Op::TileSplit => {
            let imgs = need_images(0, "一张图")?;
            let (tw, th, ov) = (u(&p0, "tile_width").max(1), u(&p0, "tile_height").max(1), u(&p0, "overlap"));
            let mut v = Vec::new();
            for img in &imgs {
                for (xs, ys, xe, ye) in tile_grid(img.width() as usize, img.height() as usize, tw, th, ov) {
                    v.push(image::imageops::crop_imm(img, xs as u32, ys as u32, (xe - xs) as u32, (ye - ys) as u32).to_image());
                }
            }
            out(vec![image_out(v)])
        }
        Op::TileMerge => {
            let tiles = need_images(0, "图块")?;
            let (w, h, ov) = (u(&p0, "final_width").max(1), u(&p0, "final_height").max(1), u(&p0, "overlap"));
            let (tw, th) = (tiles[0].width() as usize, tiles[0].height() as usize);
            let per = tile_grid(w, h, tw, th, ov).len().max(1);
            // (a picture's worth of tiles after another's: one picture each)
            let v = tiles.chunks(per).map(|c| merge_tiles(c, w, h, ov)).collect();
            out(vec![image_out(v)])
        }
        Op::RepeatImage => {
            let imgs = need_images(0, "一张图")?;
            let n = u(&p0, "amount").max(1);
            out(vec![image_out((0..n).flat_map(|_| imgs.iter().cloned()).collect())])
        }
        Op::ImageGrid => {
            let imgs = need_images(0, "图")?;
            let (cols, cw, ch, pad) = (u(&p0, "columns").max(1), u(&p0, "cell_width").max(1) as u32, u(&p0, "cell_height").max(1) as u32, u(&p0, "padding") as u32);
            let rows = imgs.len().div_ceil(cols);
            let (gw, gh) = (cols as u32 * cw + (cols as u32 - 1) * pad, rows as u32 * ch + (rows as u32 - 1) * pad);
            if gw > ops::MAX_SIDE || gh > ops::MAX_SIDE {
                return Err(format!("网格 {gw} × {gh}，超过 {} 像素", ops::MAX_SIDE));
            }
            let mut grid = RgbaImage::from_pixel(gw, gh, Rgba([0, 0, 0, 255]));
            for (i, img) in imgs.iter().enumerate() {
                let mut cell = ops::scale(img, ops::method("lanczos"), cw, ch, false);
                // (pasted as RGB: alpha dropped)
                for p in cell.pixels_mut() {
                    p[3] = 255;
                }
                image::imageops::replace(&mut grid, &cell, ((i % cols) as u32 * (cw + pad)) as i64, ((i / cols) as u32 * (ch + pad)) as i64);
            }
            out(vec![image_out(vec![grid])])
        }
        Op::ShuffleImages => {
            let list = ins.first().cloned().flatten().filter(|d| d.len() > 0).ok_or("少要打乱的一串")?;
            let texts = texts_at(ins, 1).filter(|t| !t.is_empty());
            if let Some(t) = &texts
                && t.len() < list.len()
            {
                return Err(format!("文本只有 {} 条，要打乱的有 {} 项", t.len(), list.len()));
            }
            let idx = Mt::new(num_of(&p0, "seed").max(0.0) as u64).permutation(list.len());
            let t = texts.map(|t| Data::Text(idx.iter().map(|i| t[*i].clone()).collect()));
            out(vec![Some(list.pick(&idx)), t])
        }
        Op::Dedup => {
            let imgs = match ins.first() {
                Some(Some(Data::Image(v))) if !v.is_empty() => v.clone(),
                _ => return Err("少图".into()),
            };
            let thr = num_of(&p0, "similarity_threshold") as f32;
            let hashes: Vec<u64> = imgs.iter().map(|p| ahash(&p.to_rgba())).collect();
            let mut keep: Vec<usize> = Vec::new();
            for i in 0..imgs.len() {
                if !keep.iter().any(|j| 1.0 - (hashes[i] ^ hashes[*j]).count_ones() as f32 / 64.0 >= thr) {
                    keep.push(i);
                }
            }
            out(vec![Some(Data::Image(keep.iter().map(|i| imgs[*i].clone()).collect()))])
        }
        Op::TextOverlay => {
            let imgs = need_images(0, "一张图")?;
            let n = imgs.len().max(nums.len());
            let mut ctx = fluent::TextCtx::new(1.0);
            let v = (0..n).map(|k| text_overlay(&mut ctx, cyc(&imgs, k), &nums.params(k))).collect::<Result<Vec<_>, _>>()?;
            out(vec![image_out(v)])
        }
        Op::SaveAnimated => save_animated(&need_images(0, "图")?, &p0, dirs),
        Op::LoadFolder => load_folder(&dirs.inputs, &s(&p0, "folder")),
        Op::SaveFolder => {
            let imgs = need_images(0, "图")?;
            save_folder(&imgs, texts_at(ins, 1).as_deref(), &p0, &dirs.outputs)
        }
        Op::ColorToMask => {
            let imgs = need_images(0, "一张图")?;
            let v = (0..imgs.len().max(nums.len()))
                .map(|k| {
                    let [r, g, b] = parse_color(&s(&nums.params(k), "color"))?;
                    let img = cyc(&imgs, k);
                    Ok(GrayImage::from_fn(img.width(), img.height(), |x, y| {
                        let q = img[(x, y)];
                        Luma([if q[0] == r && q[1] == g && q[2] == b { 255 } else { 0 }])
                    }))
                })
                .collect::<Result<Vec<_>, String>>()?;
            out(vec![mask_out(v)])
        }
        Op::CropMask => {
            let masks = need_masks(0, "遮罩")?;
            let v = (0..masks.len().max(nums.len()))
                .map(|k| {
                    let p = nums.params(k);
                    let m = cyc(&masks, k);
                    let (x, y) = (u(&p, "x").min(m.width() as usize) as u32, u(&p, "y").min(m.height() as usize) as u32);
                    let (w, h) = ((u(&p, "width") as u32).min(m.width() - x).max(1), (u(&p, "height") as u32).min(m.height() - y).max(1));
                    image::imageops::crop_imm(m, x.min(m.width() - 1), y.min(m.height() - 1), w, h).to_image()
                })
                .collect();
            out(vec![mask_out(v)])
        }
        Op::FeatherMask => {
            let masks = need_masks(0, "遮罩")?;
            let v = (0..masks.len().max(nums.len())).map(|k| feather(cyc(&masks, k), &nums.params(k))).collect();
            out(vec![mask_out(v)])
        }
        Op::MaskBatch => {
            let all: Vec<GrayImage> = (0..ins.len()).filter_map(|i| masks_at(ins, i)).flatten().collect();
            let first = all.first().ok_or("少遮罩")?;
            let (w, h) = first.dimensions();
            out(vec![mask_out(all.iter().map(|m| if m.dimensions() == (w, h) { m.clone() } else { resize_mask(m, w, h, true) }).collect())])
        }
        _ => Err("这个节点不在本机做".into()),
    }
}

/// A mask at another size: bilinear (centre-cropped to the ratio first, `crop`).
pub fn resize_mask(m: &GrayImage, w: u32, h: u32, crop: bool) -> GrayImage {
    if m.dimensions() == (w, h) {
        return m.clone();
    }
    via_rgba(m, |x| ops::scale(x, ops::method("bilinear"), w, h, crop))
}

// ---------------------------------------------------------------- Quantize

/// Image Quantize: a median-cut palette of `colors`, then each pixel its nearest (dithered as `dither`, `DITHERS`).
pub fn quantize(img: &RgbaImage, colors: usize, dither: usize) -> RgbaImage {
    let px: Vec<[u8; 3]> = img.pixels().map(|p| [p[0], p[1], p[2]]).collect();
    let pal = median_cut(&px, colors);
    let near = |c: [f32; 3]| -> usize {
        let mut best = (f32::MAX, 0);
        for (i, q) in pal.iter().enumerate() {
            let d = (0..3).map(|k| (c[k] - q[k] as f32).powi(2)).sum::<f32>();
            if d < best.0 {
                best = (d, i);
            }
        }
        best.1
    };
    let (w, h) = (img.width() as usize, img.height() as usize);
    let mut idx = vec![0usize; w * h];
    match dither {
        1 => {
            let mut buf: Vec<[f32; 3]> = px.iter().map(|c| [c[0] as f32, c[1] as f32, c[2] as f32]).collect();
            for y in 0..h {
                for x in 0..w {
                    let i = y * w + x;
                    let c = buf[i].map(|v| v.clamp(0.0, 255.0));
                    let k = near(c);
                    idx[i] = k;
                    let e = [c[0] - pal[k][0] as f32, c[1] - pal[k][1] as f32, c[2] - pal[k][2] as f32];
                    let mut push = |dx: i64, dy: i64, f: f32| {
                        let (nx, ny) = (x as i64 + dx, y as i64 + dy);
                        if nx >= 0 && (nx as usize) < w && (ny as usize) < h {
                            let j = ny as usize * w + nx as usize;
                            for c in 0..3 {
                                buf[j][c] += e[c] * f;
                            }
                        }
                    };
                    push(1, 0, 7.0 / 16.0);
                    push(-1, 1, 3.0 / 16.0);
                    push(0, 1, 5.0 / 16.0);
                    push(1, 1, 1.0 / 16.0);
                }
            }
        }
        d if d >= 2 => {
            let order = 1usize << (d - 1);
            let m = bayer(order);
            let spread = 2.0 * 256.0 / pal.len().max(1) as f64;
            let mut cache = std::collections::HashMap::new();
            for y in 0..h {
                for x in 0..w {
                    let t = (spread * m[y % order][x % order] + 0.5) as f32;
                    let c = px[y * w + x].map(|v| (v as f32 + t).clamp(0.0, 255.0).trunc());
                    let key = (c[0] as u32) << 16 | (c[1] as u32) << 8 | c[2] as u32;
                    idx[y * w + x] = *cache.entry(key).or_insert_with(|| near(c));
                }
            }
        }
        _ => {
            let mut cache = std::collections::HashMap::new();
            for (i, c) in px.iter().enumerate() {
                let key = (c[0] as u32) << 16 | (c[1] as u32) << 8 | c[2] as u32;
                idx[i] = *cache.entry(key).or_insert_with(|| near(c.map(|v| v as f32)));
            }
        }
    }
    RgbaImage::from_fn(w as u32, h as u32, |x, y| {
        let q = pal[idx[y as usize * w + x as usize]];
        Rgba([q[0], q[1], q[2], img[(x, y)][3]])
    })
}

/// The Bayer matrix of an order (a power of two), as ComfyUI builds it.
fn bayer(order: usize) -> Vec<Vec<f64>> {
    let mut m = vec![vec![0.0]];
    let mut n = 0;
    while m.len() < order {
        n += 1;
        let q = 4f64.powi(n);
        let s = m.len();
        let mut next = vec![vec![0.0; 2 * s]; 2 * s];
        for y in 0..s {
            for x in 0..s {
                let v = q * m[y][x];
                next[y][x] = (v - 1.5) / q;
                next[y][x + s] = (v + 0.5) / q;
                next[y + s][x] = (v + 1.5) / q;
                next[y + s][x + s] = (v - 0.5) / q;
            }
        }
        m = next;
    }
    m
}

/// A palette of at most `n` colours by median cut: the box with the widest channel split at its median, until there are
/// `n` boxes (or no box can be split); each colour the mean of its box.
fn median_cut(px: &[[u8; 3]], n: usize) -> Vec<[u8; 3]> {
    let mut counts = std::collections::HashMap::<[u8; 3], u32>::new();
    for c in px {
        *counts.entry(*c).or_default() += 1;
    }
    let mut colors: Vec<([u8; 3], u32)> = counts.into_iter().collect();
    colors.sort();
    if colors.len() <= n {
        return colors.into_iter().map(|(c, _)| c).collect();
    }
    let mut boxes: Vec<Vec<([u8; 3], u32)>> = vec![colors];
    while boxes.len() < n {
        let range = |b: &Vec<([u8; 3], u32)>| -> (u8, usize) { (0..3).map(|k| (b.iter().map(|c| c.0[k]).max().unwrap_or(0) - b.iter().map(|c| c.0[k]).min().unwrap_or(0), k)).max().unwrap_or((0, 0)) };
        let Some((bi, _)) = boxes.iter().enumerate().filter(|(_, b)| b.len() > 1).max_by_key(|(_, b)| (range(b).0 as u64) * b.iter().map(|c| c.1 as u64).sum::<u64>()) else { break };
        let mut b = boxes.swap_remove(bi);
        let k = range(&b).1;
        b.sort_by_key(|c| c.0[k]);
        let total: u64 = b.iter().map(|c| c.1 as u64).sum();
        let mut acc = 0;
        let mut cut = 1;
        for (i, c) in b.iter().enumerate() {
            acc += c.1 as u64;
            if acc * 2 >= total {
                cut = (i + 1).clamp(1, b.len() - 1);
                break;
            }
        }
        let rest = b.split_off(cut);
        boxes.push(b);
        boxes.push(rest);
    }
    boxes
        .iter()
        .map(|b| {
            let t: f64 = b.iter().map(|c| c.1 as f64).sum();
            std::array::from_fn(|k| (b.iter().map(|c| c.0[k] as f64 * c.1 as f64).sum::<f64>() / t).round() as u8)
        })
        .collect()
}

// ---------------------------------------------------------------- Color Transfer

fn srgb_lin(c: f32) -> f32 {
    if c > 0.04045 { ((c + 0.055) / 1.055).powf(2.4) } else { c / 12.92 }
}

fn lin_srgb(l: f32) -> f32 {
    (if l > 0.003_130_8 { 1.055 * l.max(0.003_130_8).powf(1.0 / 2.4) - 0.055 } else { 12.92 * l }).clamp(0.0, 1.0)
}

/// kornia's rgb_to_lab of a pixel.
fn lab(rgb: [f32; 3]) -> [f32; 3] {
    let [r, g, b] = rgb.map(srgb_lin);
    let x = (0.412453 * r + 0.357580 * g + 0.180423 * b) / 0.95047;
    let y = 0.212671 * r + 0.715160 * g + 0.072169 * b;
    let z = (0.019334 * r + 0.119193 * g + 0.950227 * b) / 1.08883;
    let f = |t: f32| if t > 0.008856 { t.max(0.008856).cbrt() } else { 7.787 * t + 4.0 / 29.0 };
    let (fx, fy, fz) = (f(x), f(y), f(z));
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// kornia's lab_to_rgb of a pixel (clipped).
fn unlab(l: [f32; 3]) -> [f32; 3] {
    let fy = (l[0] + 16.0) / 116.0;
    let fx = l[1] / 500.0 + fy;
    let fz = (fy - l[2] / 200.0).max(0.0);
    let t = |f: f32| if f > 0.206_896_6 { f * f * f } else { (f - 4.0 / 29.0) / 7.787 };
    let (x, y, z) = (t(fx) * 0.95047, t(fy), t(fz) * 1.08883);
    let r = 3.240_481_3 * x - 1.537_151_5 * y - 0.498_536_3 * z;
    let g = -0.969_254_9 * x + 1.875_990_0 * y + 0.041_555_93 * z;
    let b = 0.055_646_64 * x - 0.204_041_34 * y + 1.057_311_1 * z;
    [r, g, b].map(lin_srgb)
}

type M3 = [[f64; 3]; 3];

fn mm(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

fn tr(a: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]))
}

/// Eigenvalues and eigenvectors (columns) of a symmetric 3 × 3 (Jacobi).
fn eigh(a: &M3) -> ([f64; 3], M3) {
    let mut a = *a;
    let mut v: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..64 {
        let (mut p, mut q, mut big) = (0, 1, 0.0);
        for i in 0..3 {
            for j in i + 1..3 {
                if a[i][j].abs() > big {
                    (p, q, big) = (i, j, a[i][j].abs());
                }
            }
        }
        if big < 1e-15 {
            break;
        }
        let th = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        let t = th.signum() / (th.abs() + (th * th + 1.0).sqrt());
        let t = if th == 0.0 { 1.0 } else { t };
        let (c, s) = (1.0 / (t * t + 1.0).sqrt(), t / (t * t + 1.0).sqrt());
        let mut r: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        r[p][p] = c;
        r[q][q] = c;
        r[p][q] = s;
        r[q][p] = -s;
        a = mm(&tr(&r), &mm(&a, &r));
        v = mm(&v, &r);
    }
    ([a[0][0], a[1][1], a[2][2]], v)
}

/// The MKL transfer matrix from covariance `cs` to `cr`.
fn mkl(cs: &M3, cr: &M3) -> M3 {
    let eps = 1e-6;
    let (ls, vs) = eigh(cs);
    let ss = ls.map(|l| l.max(0.0).sqrt().max(eps));
    let a: M3 = std::array::from_fn(|i| std::array::from_fn(|j| vs[i][j] * ss[j]));
    let mid = mm(&tr(&a), &mm(cr, &a));
    let (lm, vm) = eigh(&mid);
    let sm = lm.map(|l| l.max(0.0).sqrt());
    let ai: M3 = std::array::from_fn(|i| std::array::from_fn(|j| vs[i][j] / ss[j]));
    let vsm: M3 = std::array::from_fn(|i| std::array::from_fn(|j| vm[i][j] * sm[j]));
    let mh = mm(&vsm, &tr(&vm));
    mm(&ai, &mm(&mh, &tr(&ai)))
}

struct Stats {
    mean: [f64; 3],
    sd: [f64; 3],
    cov: M3,
}

fn frame_stats(x: &[[f32; 3]]) -> Stats {
    let n = x.len().max(1) as f64;
    let mean: [f64; 3] = std::array::from_fn(|k| x.iter().map(|p| p[k] as f64).sum::<f64>() / n);
    let cov: M3 = std::array::from_fn(|i| std::array::from_fn(|j| x.iter().map(|p| (p[i] as f64 - mean[i]) * (p[j] as f64 - mean[j])).sum::<f64>() / n));
    let sd = std::array::from_fn(|k| cov[k][k].sqrt().max(1e-6));
    Stats { mean, sd, cov }
}

fn pool_stats(frames: &[Vec<[f32; 3]>]) -> Stats {
    let n = frames.len().max(1) as f64;
    let mean: [f64; 3] = std::array::from_fn(|k| frames.iter().map(|f| f.iter().map(|p| p[k] as f64).sum::<f64>() / f.len().max(1) as f64).sum::<f64>() / n);
    let cov: M3 = std::array::from_fn(|i| std::array::from_fn(|j| frames.iter().map(|f| f.iter().map(|p| (p[i] as f64 - mean[i]) * (p[j] as f64 - mean[j])).sum::<f64>() / f.len().max(1) as f64).sum::<f64>() / n));
    let sd = std::array::from_fn(|k| cov[k][k].sqrt().max(1e-6));
    Stats { mean, sd, cov }
}

fn rgb_px(img: &RgbaImage) -> Vec<[f32; 3]> {
    img.pixels().map(|p| [p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0]).collect()
}

/// Color Transfer: `method` (`TRANSFERS`), statistics `stats` (`STATS`).
pub fn color_transfer(target: &[RgbaImage], refs: &[RgbaImage], method: usize, stats: usize, target_index: usize, strength: f32) -> Vec<RgbaImage> {
    if strength == 0.0 {
        return target.to_vec();
    }
    let lerp = |a: f32, b: f32| if strength == 1.0 { b } else { a + (b - a) * strength };
    let finish = |img: &RgbaImage, rgb: Vec<[f32; 3]>| {
        RgbaImage::from_fn(img.width(), img.height(), |x, y| {
            let p = rgb[(y * img.width() + x) as usize];
            let u = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
            Rgba([u(p[0]), u(p[1]), u(p[2]), img[(x, y)][3]])
        })
    };
    let ti = target_index.min(target.len() - 1);
    match method {
        // (histogram matching per channel)
        2 => {
            let bins = |v: f32| ((v * 255.0) as i64).clamp(0, 255) as usize;
            let cdf = |frames: &[&RgbaImage]| -> [Vec<f64>; 3] {
                std::array::from_fn(|c| {
                    let mut h = [0f64; 256];
                    for f in frames {
                        for p in f.pixels() {
                            h[bins(p[c] as f32 / 255.0)] += 1.0;
                        }
                    }
                    let mut acc = 0.0;
                    let mut cdf: Vec<f64> = h
                        .iter()
                        .map(|v| {
                            acc += v;
                            acc
                        })
                        .collect();
                    let last = cdf[255].max(1.0);
                    cdf.iter_mut().for_each(|v| *v /= last);
                    cdf
                })
            };
            let lut = |s: &[Vec<f64>; 3], r: &[Vec<f64>; 3]| -> [Vec<f32>; 3] { std::array::from_fn(|c| (0..256).map(|i| (r[c].partition_point(|x| *x < s[c][i]).min(255)) as f32 / 255.0).collect()) };
            let all_r: Vec<&RgbaImage> = refs.iter().collect();
            let all_t: Vec<&RgbaImage> = target.iter().collect();
            let shared = match stats {
                1 => Some(lut(&cdf(&all_t), &cdf(&all_r))),
                2 => Some(lut(&cdf(&[&target[ti]]), &cdf(&all_r))),
                _ => None,
            };
            target
                .iter()
                .enumerate()
                .map(|(i, img)| {
                    let l = shared.clone().unwrap_or_else(|| lut(&cdf(&[img]), &cdf(&[&refs[i.min(refs.len() - 1)]])));
                    let rgb = rgb_px(img).iter().map(|p| std::array::from_fn(|c| lerp(p[c], l[c][bins(p[c])]))).collect();
                    finish(img, rgb)
                })
                .collect()
        }
        3 => target
            .iter()
            .enumerate()
            .map(|(i, img)| {
                let r = &refs[i.min(refs.len() - 1)];
                let r = if r.dimensions() == img.dimensions() { r.clone() } else { ops::scale(r, ops::method("bilinear"), img.width(), img.height(), false) };
                let m = wavelet_reconstruction(&F::with(img, 3), &F::with(&r, 3));
                let src = rgb_px(img);
                let rgb = (0..src.len()).map(|k| std::array::from_fn(|c| lerp(src[k][c], m.d[k * 3 + c]))).collect();
                finish(img, rgb)
            })
            .collect(),
        _ => {
            let labs = |imgs: &[RgbaImage]| imgs.iter().map(|i| rgb_px(i).into_iter().map(lab).collect::<Vec<_>>()).collect::<Vec<_>>();
            let (lt, lr) = (labs(target), labs(refs));
            let reinhard = method == 0;
            let ref_pooled = pool_stats(&lr);
            let shared_src = match stats {
                1 => Some(pool_stats(&lt)),
                2 => Some(frame_stats(&lt[ti])),
                _ => None,
            };
            target
                .iter()
                .enumerate()
                .map(|(i, img)| {
                    let x = &lt[i];
                    let s = shared_src.as_ref().map(|s| Stats { mean: s.mean, sd: s.sd, cov: s.cov }).unwrap_or_else(|| frame_stats(x));
                    let r = if lr.len() == 1 || stats != 0 { Stats { mean: ref_pooled.mean, sd: ref_pooled.sd, cov: ref_pooled.cov } } else { frame_stats(&lr[i.min(lr.len() - 1)]) };
                    let m = if reinhard { None } else { Some(mkl(&s.cov, &r.cov)) };
                    let rgb = x
                        .iter()
                        .map(|p| {
                            let c: [f64; 3] = std::array::from_fn(|k| p[k] as f64 - s.mean[k]);
                            let f: [f64; 3] = match &m {
                                None => std::array::from_fn(|k| c[k] * (r.sd[k] / s.sd[k]) + r.mean[k]),
                                Some(m) => std::array::from_fn(|k| (0..3).map(|j| m[k][j] * c[j]).sum::<f64>() + r.mean[k]),
                            };
                            unlab(std::array::from_fn(|k| lerp(p[k], f[k] as f32)))
                        })
                        .collect();
                    finish(img, rgb)
                })
                .collect()
        }
    }
}

/// SeedVR's wavelet colour fix: the content's detail over the style's low frequencies (5 levels).
fn wavelet_reconstruction(content: &F, style: &F) -> F {
    let decompose = |f: &F| -> (F, F) {
        let mut high = F::new(f.w, f.h, f.c, 0.0);
        let mut img = f.clone();
        for i in 0..5 {
            let low = wavelet_blur(&img, 1 << i);
            for k in 0..high.d.len() {
                high.d[k] += img.d[k] - low.d[k];
            }
            img = low;
        }
        (high, img)
    };
    let (high, _) = decompose(content);
    let (_, low) = decompose(style);
    F { d: high.d.iter().zip(&low.d).map(|(a, b)| a + b).collect(), ..high }
}

fn wavelet_blur(f: &F, radius: usize) -> F {
    let clamp = |i: i64, n: usize| i.clamp(0, n as i64 - 1) as usize;
    let k = [1.0 / 4.0, 1.0 / 2.0, 1.0 / 4.0];
    let mut out = f.clone();
    for (axis, src) in [(0, f.clone()), (1, F::new(0, 0, 0, 0.0))] {
        let src = if axis == 0 { src } else { out.clone() };
        for y in 0..f.h {
            for x in 0..f.w {
                for c in 0..f.c {
                    let mut s = 0.0;
                    for (t, kv) in k.iter().enumerate() {
                        let o = (t as i64 - 1) * radius as i64;
                        s += kv * if axis == 0 { src.at(clamp(x as i64 + o, f.w), y, c) } else { src.at(x, clamp(y as i64 + o, f.h), c) };
                    }
                    out.set(x, y, c, s);
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------- Morphology, Canny

/// A sliding min or max over `n` values `k` wide (from i − k/2 to i + k − 1 − k/2, what is outside left out).
fn slide(v: &[f32], k: usize, max: bool) -> Vec<f32> {
    let n = v.len();
    let before = k / 2;
    let after = k - 1 - before;
    let mut out = vec![0.0; n];
    let mut dq: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
    let better = |a: f32, b: f32| if max { a >= b } else { a <= b };
    let mut next = 0;
    for i in 0..n {
        let hi = (i + after).min(n - 1);
        while next <= hi {
            while dq.back().is_some_and(|&j| better(v[next], v[j])) {
                dq.pop_back();
            }
            dq.push_back(next);
            next += 1;
        }
        let lo = i.saturating_sub(before);
        while dq.front().is_some_and(|&j| j < lo) {
            dq.pop_front();
        }
        out[i] = v[*dq.front().expect("window")];
    }
    out
}

fn morph_plane(p: &[f32], w: usize, h: usize, k: usize, max: bool) -> Vec<f32> {
    let mut rows = vec![0.0; w * h];
    for y in 0..h {
        rows[y * w..(y + 1) * w].copy_from_slice(&slide(&p[y * w..(y + 1) * w], k, max));
    }
    let mut out = vec![0.0; w * h];
    for x in 0..w {
        let col: Vec<f32> = (0..h).map(|y| rows[y * w + x]).collect();
        for (y, v) in slide(&col, k, max).into_iter().enumerate() {
            out[y * w + x] = v;
        }
    }
    out
}

/// Morphology with a flat k × k square (`MORPH_OPS`), every channel.
pub fn morphology(f: &F, op: usize, k: usize) -> F {
    let planes: Vec<Vec<f32>> = (0..f.c)
        .map(|c| {
            let p = f.plane(c);
            let (w, h) = (f.w, f.h);
            let er = |x: &[f32]| morph_plane(x, w, h, k, false);
            let di = |x: &[f32]| morph_plane(x, w, h, k, true);
            match op {
                0 => er(&p),
                1 => di(&p),
                2 => di(&er(&p)),
                3 => er(&di(&p)),
                4 => di(&p).iter().zip(er(&p)).map(|(a, b)| a - b).collect(),
                // bottom hat: closing − x; top hat: x − opening
                5 => er(&di(&p)).iter().zip(&p).map(|(a, b)| a - b).collect(),
                _ => p.iter().zip(di(&er(&p))).map(|(a, b)| a - b).collect(),
            }
        })
        .collect();
    F::from_planes(f.w, f.h, &planes)
}

/// kornia's Canny on the grey of a picture: 0 or 1 a pixel.
pub fn canny(f: &F, low: f32, high: f32) -> Vec<f32> {
    let (w, h) = (f.w, f.h);
    let grey: Vec<f32> = (0..w * h).map(|i| 0.299 * f.d[i * f.c] + 0.587 * f.d[i * f.c + 1] + 0.114 * f.d[i * f.c + 2]).collect();
    let g: Vec<f32> = {
        let raw: Vec<f32> = (-2..=2).map(|x: i32| (-(x * x) as f32 / 2.0).exp()).collect();
        let s: f32 = raw.iter().sum();
        raw.into_iter().map(|v| v / s).collect()
    };
    let blurred = separable(&F { w, h, c: 1, d: grey }, &g, 1, reflect).d;
    let at = |v: &[f32], x: i64, y: i64| v[y.clamp(0, h as i64 - 1) as usize * w + x.clamp(0, w as i64 - 1) as usize];
    let mut mag = vec![0f32; w * h];
    let mut dir = vec![0usize; w * h];
    for y in 0..h as i64 {
        for x in 0..w as i64 {
            let b = |dx: i64, dy: i64| at(&blurred, x + dx, y + dy);
            let gx = -b(-1, -1) + b(1, -1) - 2.0 * b(-1, 0) + 2.0 * b(1, 0) - b(-1, 1) + b(1, 1);
            let gy = -b(-1, -1) - 2.0 * b(0, -1) - b(1, -1) + b(-1, 1) + 2.0 * b(0, 1) + b(1, 1);
            let i = y as usize * w + x as usize;
            mag[i] = (gx * gx + gy * gy + 1e-6).sqrt();
            let ang = (gy.atan2(gx).to_degrees() / 45.0).round_ties_even() * 45.0;
            dir[i] = ((ang / 45.0).rem_euclid(8.0)) as usize % 8;
        }
    }
    const DIRS: [(i64, i64); 8] = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)];
    let nb = |v: &[f32], x: usize, y: usize, k: usize| -> f32 {
        let (dy, dx) = DIRS[k];
        let (nx, ny) = (x as i64 + dx, y as i64 + dy);
        if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 { 0.0 } else { v[ny as usize * w + nx as usize] }
    };
    let mut edges = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let (pos, neg) = (dir[i], (dir[i] + 4) % 8);
            let m = mag[i];
            let keep = (m - nb(&mag, x, y, pos)).min(m - nb(&mag, x, y, neg)) > 0.0;
            let m = if keep { m } else { 0.0 };
            edges[i] = if m > low { 0.5 } else { 0.0 } + if m > high { 0.5 } else { 0.0 };
        }
    }
    loop {
        let mut hm = vec![0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let strong_near = (0..8).any(|k| nb(&edges, x, y, k) == 1.0);
                hm[i] = if edges[i] == 1.0 || (edges[i] == 0.5 && strong_near) { 1.0 } else { 0.0 };
            }
        }
        let next: Vec<f32> = (0..w * h).map(|i| if hm[i] == 0.0 && edges[i] == 0.5 { 0.5 } else { hm[i] }).collect();
        if next == edges {
            return hm;
        }
        edges = next;
    }
}

// ---------------------------------------------------------------- Porter-Duff

fn porter_duff(src: &RgbaImage, sa: &GrayImage, dst: &RgbaImage, da: &GrayImage, mode: usize) -> (RgbaImage, GrayImage) {
    let (w, h) = dst.dimensions();
    let bicubic = |i: &RgbaImage| ops::scale(i, ops::method("bicubic"), w, h, true);
    let src = if src.dimensions() == (w, h) { src.clone() } else { bicubic(src) };
    let da = if da.dimensions() == (w, h) { da.clone() } else { via_rgba(da, bicubic) };
    let sa = if sa.dimensions() == da.dimensions() { sa.clone() } else { via_rgba(sa, |i| ops::scale(i, ops::method("bicubic"), da.width(), da.height(), true)) };
    let opaque = dst.pixels().all(|p| p[3] == 255);
    let c = if opaque { 3 } else { 4 };
    let (fs, fd) = (F::with(&src, c), F::with(dst, c));
    let mut o = F::new(w as usize, h as usize, c, 0.0);
    let mut m = vec![0f32; (w * h) as usize];
    for i in 0..(w * h) as usize {
        let (x, y) = ((i % w as usize) as u32, (i / w as usize) as u32);
        let a_s = 1.0 - sa[(x, y)][0] as f32 / 255.0;
        let a_d = 1.0 - da[(x, y)][0] as f32 / 255.0;
        let a = match mode {
            0 => (a_s + a_d).clamp(0.0, 1.0),
            1 => 0.0,
            3 => a_d,
            4 => a_s,
            5 | 14 => a_s * a_d,
            6 => (1.0 - a_s) * a_d,
            7 => a_d + (1.0 - a_d) * a_s,
            12 => a_s,
            13 => a_d,
            15 => (1.0 - a_d) * a_s,
            16 => a_s + (1.0 - a_s) * a_d,
            17 => (1.0 - a_d) * a_s + (1.0 - a_s) * a_d,
            _ => a_s + a_d - a_s * a_d,
        };
        for ch in 0..c {
            let s = fs.d[i * c + ch] * a_s;
            let d = fd.d[i * c + ch] * a_d;
            let v = match mode {
                0 => (s + d).clamp(0.0, 1.0),
                1 => 0.0,
                2 => (1.0 - a_d) * s + (1.0 - a_s) * d + (s * a_d).min(d * a_s),
                3 => d,
                4 => a_s * d + (1.0 - a_d) * s,
                5 => d * a_s,
                6 => (1.0 - a_s) * d,
                7 => d + (1.0 - a_d) * s,
                8 => (1.0 - a_d) * s + (1.0 - a_s) * d + (s * a_d).max(d * a_s),
                9 => (1.0 - a_d) * s + (1.0 - a_s) * d + s * d,
                10 => (1.0 - a_d) * s + (1.0 - a_s) * d + if 2.0 * d < a_d { 2.0 * s * d } else { a_s * a_d - 2.0 * (a_s - s) * (a_d - d) },
                11 => s + d - s * d,
                12 => s,
                13 => a_d * s + (1.0 - a_s) * d,
                14 => s * a_d,
                15 => (1.0 - a_d) * s,
                16 => s + (1.0 - a_s) * d,
                _ => (1.0 - a_d) * s + (1.0 - a_s) * d,
            };
            o.d[i * c + ch] = if a > 1e-5 { (v / a).clamp(0.0, 1.0) } else { 0.0 };
        }
        m[i] = 1.0 - a;
    }
    (o.img(), mask_of(w as usize, h as usize, &m))
}

// ---------------------------------------------------------------- Pad, Crop to Mask, tiles

/// Pad Image: by pixels, by a multiplier or to a multiple (`PAD_TYPES`); with a colour (feathered into the picture) or
/// mirrored (`PAD_STYLES`).
fn pad_image(img: &RgbaImage, p: &Params) -> Result<RgbaImage, String> {
    let (w, h) = (img.width() as i64, img.height() as i64);
    let num = |k: &str| num_of(p, k);
    let split = |t: i64| (t / 2, t - t / 2);
    let (l, t, r, b) = match PAD_TYPES.iter().position(|x| *x == str_of(p, "padding_type")).unwrap_or(0) {
        0 => (num("left") as i64, num("top") as i64, num("right") as i64, num("bottom") as i64),
        1 => {
            let m = num("multiplier");
            let (l, r) = split((w as f64 * m).round_ties_even() as i64 - w);
            let (t, b) = split((h as f64 * m).round_ties_even() as i64 - h);
            (l, t, r, b)
        }
        _ => {
            let k = (num("multiple") as i64).max(1);
            let (l, r) = split((-w).rem_euclid(k));
            let (t, b) = split((-h).rem_euclid(k));
            (l, t, r, b)
        }
    };
    if l == 0 && t == 0 && r == 0 && b == 0 {
        return Ok(img.clone());
    }
    let (nw, nh) = (w + l + r, h + t + b);
    if nw > ops::MAX_SIDE as i64 || nh > ops::MAX_SIDE as i64 {
        return Err(format!("补出来 {nw} × {nh}，超过 {} 像素", ops::MAX_SIDE));
    }
    if str_of(p, "padding_style") == "镜像" {
        let idx = |i: i64, n: i64| -> u32 {
            let period = (2 * (n - 1)).max(1);
            let m = i.abs() % period;
            (if m < n { m } else { period - m }) as u32
        };
        return Ok(RgbaImage::from_fn(nw as u32, nh as u32, |x, y| img[(idx(x as i64 - l, w), idx(y as i64 - t, h))]));
    }
    // (a colour that does not read is white, as ComfyUI's hex_to_rgb)
    let col = str_of(p, "color");
    let hex = col.trim().trim_start_matches('#');
    let [cr, cg, cb] = if hex.len() == 6 { parse_color(hex).unwrap_or([255, 255, 255]) } else { [255, 255, 255] };
    let fill = [cr as f32 / 255.0, cg as f32 / 255.0, cb as f32 / 255.0, 1.0];
    let f = F::with(img, 4);
    let feather = num("feathering").max(0.0) as i64;
    let w1d = |size: i64, before: i64, after: i64| -> Vec<f32> {
        (0..size)
            .map(|i| {
                let mut d = feather;
                if before > 0 {
                    d = d.min(i);
                }
                if after > 0 {
                    d = d.min(size - 1 - i);
                }
                (((feather - d) as f32) / (feather + 1) as f32).powi(2)
            })
            .collect()
    };
    let (wx, wy) = (w1d(w, l, r), w1d(h, t, b));
    let mut out = RgbaImage::from_pixel(nw as u32, nh as u32, Rgba(fill.map(|v| (v * 255.0).round() as u8)));
    for y in 0..h as usize {
        for x in 0..w as usize {
            let wt = if feather > 0 { wx[x].max(wy[y]) } else { 0.0 };
            let px: [u8; 4] = std::array::from_fn(|c| {
                let a = f.at(x, y, c);
                let v = if wt < 0.5 { a + wt * (fill[c] - a) } else { fill[c] - (fill[c] - a) * (1.0 - wt) };
                (v.clamp(0.0, 1.0) * 255.0).round() as u8
            });
            out.put_pixel((x as i64 + l) as u32, (y as i64 + t) as u32, Rgba(px));
        }
    }
    Ok(out)
}

/// Crop Image to Mask (one picture).
fn crop_to_mask(img: &RgbaImage, m: &GrayImage, width: usize, height: usize, pad: f32, grow: i32, bg: [u8; 3]) -> RgbaImage {
    let (mut w, mut h) = (img.width() as usize, img.height() as usize);
    let mut mk = mask_f(m);
    // (a mask white around the edge and dark in the middle is turned round)
    let border: Vec<f32> = (0..w).map(|x| mk[x]).chain((0..w).map(|x| mk[(h - 1) * w + x])).chain((0..h).map(|y| mk[y * w])).chain((0..h).map(|y| mk[y * w + w - 1])).collect();
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len().max(1) as f32;
    let centre: Vec<f32> = (h / 4..h - h / 4).flat_map(|y| (w / 4..w - w / 4).map(move |x| (x, y))).map(|(x, y)| mk[y * w + x]).collect();
    if mean(&border) > 0.5 && mean(&centre) < 0.5 {
        mk.iter_mut().for_each(|v| *v = 1.0 - *v);
    }
    if grow != 0 {
        let k = 2 * grow.unsigned_abs() as usize + 1;
        mk = if grow > 0 { morph_plane(&mk, w, h, k, true) } else { morph_plane(&mk, w, h, k, false) };
    }
    mk.iter_mut().for_each(|v| {
        if *v < 0.05 {
            *v = 0.0
        }
    });
    let mut img = img.clone();
    let side = width.max(height);
    if w.max(h) > side {
        let s = side as f64 / w.max(h) as f64;
        let (nw, nh) = (((w as f64 * s) as u32).max(1), ((h as f64 * s) as u32).max(1));
        img = ops::scale(&img, ops::method("lanczos"), nw, nh, false);
        let mm = via_rgba(&mask_of(w, h, &mk), |x| ops::scale(x, ops::method("lanczos"), nw, nh, false));
        mk = mask_f(&mm);
        (w, h) = (nw as usize, nh as usize);
    }
    let a8: Vec<u8> = mk.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0) as u8).collect();
    let mut fg: Vec<(usize, usize)> = (0..w * h).filter(|i| a8[*i] > 204).map(|i| (i / w, i % w)).collect();
    if fg.is_empty() {
        let inv: Vec<(usize, usize)> = (0..w * h).filter(|i| 255 - a8[*i] > 204).map(|i| (i / w, i % w)).collect();
        if !inv.is_empty() {
            mk.iter_mut().for_each(|v| *v = 1.0 - *v);
            fg = inv;
        }
    }
    let aspect = width as f64 / height as f64;
    let (x1, y1, x2, y2) = if fg.is_empty() {
        (0i64, 0i64, w as i64, h as i64)
    } else {
        let (ymin, ymax) = (fg.iter().map(|p| p.0).min().unwrap_or(0), fg.iter().map(|p| p.0).max().unwrap_or(0));
        let (xmin, xmax) = (fg.iter().map(|p| p.1).min().unwrap_or(0), fg.iter().map(|p| p.1).max().unwrap_or(0));
        let (cy, cx) = ((ymin + ymax) as f64 / 2.0, (xmin + xmax) as f64 / 2.0);
        let (bw, bh) = ((xmax - xmin + 1) as f64, (ymax - ymin + 1) as f64);
        let pad = pad as f64;
        let (cw, ch) = if bw / bh.max(1.0) >= aspect { ((bw * pad) as i64, (bw / aspect * pad) as i64) } else { ((bh * aspect * pad) as i64, (bh * pad) as i64) };
        let (hw, hh) = ((cw as f64 / 2.0).ceil() as i64, (ch as f64 / 2.0).ceil() as i64);
        let (x1, y1) = ((cx - hw as f64) as i64, (cy - hh as f64) as i64);
        (x1, y1, x1 + 2 * hw, y1 + 2 * hh)
    };
    let f = F::with(&img, 3);
    let bgf = bg.map(|v| v as f32 / 255.0);
    let (cw, ch) = ((x2 - x1).max(1) as usize, (y2 - y1).max(1) as usize);
    let mut out = F::new(cw, ch, 3, 0.0);
    for y in 0..ch {
        for x in 0..cw {
            let (sx, sy) = (x as i64 + x1, y as i64 + y1);
            let inside = sx >= 0 && sy >= 0 && (sx as usize) < w && (sy as usize) < h;
            let (m, px) = if inside { (mk[sy as usize * w + sx as usize], [f.at(sx as usize, sy as usize, 0), f.at(sx as usize, sy as usize, 1), f.at(sx as usize, sy as usize, 2)]) } else { (0.0, [0.0; 3]) };
            for c in 0..3 {
                out.set(x, y, c, (px[c] * m + bgf[c] * (1.0 - m)).clamp(0.0, 1.0));
            }
        }
    }
    ops::scale(&out.img(), ops::method("lanczos"), width as u32, height as u32, false)
}

/// The tiles of a w × h picture (x0, y0, x1, y1), row by row; the last of a row / column ends at the edge.
pub fn tile_grid(w: usize, h: usize, tw: usize, th: usize, ov: usize) -> Vec<(usize, usize, usize, usize)> {
    let step = |t: usize| ((t as f64 * 0.25).max(t as f64 - ov as f64)).round_ties_even().max(1.0) as usize;
    let (sx, sy) = (step(tw), step(th));
    let mut v = Vec::new();
    let mut y = 0;
    loop {
        let ye = (y + th).min(h);
        let ys = ye.saturating_sub(th);
        let mut x = 0;
        loop {
            let xe = (x + tw).min(w);
            let xs = xe.saturating_sub(tw);
            v.push((xs, ys, xe, ye));
            if xe >= w {
                break;
            }
            x += sx;
        }
        if ye >= h {
            break;
        }
        y += sy;
    }
    v
}

fn merge_tiles(tiles: &[RgbaImage], w: usize, h: usize, ov: usize) -> RgbaImage {
    let (tw, th) = (tiles[0].width() as usize, tiles[0].height() as usize);
    let coords = tile_grid(w, h, tw, th, ov);
    let ramp = |n: usize| -> Vec<f32> { (0..n).map(|i| if ov > 0 { (std::f32::consts::PI * if n == 1 { 0.0 } else { i as f32 / (n - 1) as f32 }).sin().max(1e-5) } else { 1.0 }).collect() };
    let (wy, wx) = (ramp(th), ramp(tw));
    let mut canvas = vec![0f32; w * h * 4];
    let mut weight = vec![0f32; w * h];
    for (t, (xs, ys, xe, ye)) in tiles.iter().zip(coords) {
        let rh = (ye - ys).min(t.height() as usize);
        let rw = (xe - xs).min(t.width() as usize);
        let f = F::with(t, 4);
        for y in 0..rh {
            for x in 0..rw {
                let m = wy[y] * wx[x];
                let i = (ys + y) * w + xs + x;
                for c in 0..4 {
                    canvas[i * 4 + c] += f.at(x, y, c) * m;
                }
                weight[i] += m;
            }
        }
    }
    for (i, wt) in weight.iter().enumerate() {
        let wt = if *wt == 0.0 { 1.0 } else { *wt };
        for c in 0..4 {
            canvas[i * 4 + c] /= wt;
        }
    }
    F { w, h, c: 4, d: canvas }.img()
}

/// Feather Mask: from each side in, the mask times (x + 1) / width for that many pixels.
fn feather(m: &GrayImage, p: &Params) -> GrayImage {
    let (w, h) = (m.width() as usize, m.height() as usize);
    let mut f = mask_f(m);
    let side = |k: &str, n: usize| (num_of(p, k).max(0.0) as usize).min(n);
    let (l, r, t, b) = (side("left", w), side("right", w), side("top", h), side("bottom", h));
    for x in 0..l {
        (0..h).for_each(|y| f[y * w + x] *= (x + 1) as f32 / l as f32);
    }
    for x in 0..r {
        (0..h).for_each(|y| f[y * w + w - 1 - x] *= (x + 1) as f32 / r as f32);
    }
    for y in 0..t {
        (0..w).for_each(|x| f[y * w + x] *= (y + 1) as f32 / t as f32);
    }
    for y in 0..b {
        (0..w).for_each(|x| f[(h - 1 - y) * w + x] *= (y + 1) as f32 / b as f32);
    }
    mask_of(w, h, &f)
}

/// An 8 × 8 average hash (lanczos, Pillow's grey): a bit a pixel brighter than the mean.
fn ahash(img: &RgbaImage) -> u64 {
    let s = ops::scale(img, ops::method("lanczos"), 8, 8, false);
    let l: Vec<u32> = s.pixels().map(|p| (19595 * p[0] as u32 + 38470 * p[1] as u32 + 7471 * p[2] as u32 + 0x8000) >> 16).collect();
    let avg = l.iter().sum::<u32>() as f32 / 64.0;
    l.iter().enumerate().fold(0u64, |acc, (i, v)| if *v as f32 > avg { acc | 1 << i } else { acc })
}

// ---------------------------------------------------------------- HDR, colour spaces

const M709_TO_2020: M3 = [[0.6274038959346991, 0.3292830383778837, 0.0433130656874172], [0.0690972893582320, 0.9195403950754587, 0.0113623155663092], [0.0163914388751503, 0.0880133078772259, 0.8955952532476238]];
const M2020_TO_709: M3 = [[1.6604910021084338, -0.5876411387885494, -0.0728498633198846], [-0.1245504745215905, 1.1328998971259600, -0.0083494226043695], [-0.0181507633549053, -0.1005788980080076, 1.1187296613629125]];
const MACESCG_TO_2020: M3 = [[1.0258247476660107, -0.0200531908382148, -0.0057715568277955], [-0.0022343695199762, 1.0045865018884792, -0.0023521323685036], [-0.0050133514680893, -0.0252900718107852, 1.0303034232788744]];
const M2020_TO_ACESCG: M3 = [[0.9748949779244186, 0.0195991086370050, 0.0055059134385761], [0.0021795627977041, 0.9955354688932213, 0.0022849683090752], [0.0047972396837727, 0.0245320166345895, 0.9706707436816380]];
const LUMA709: [f32; 3] = [0.212_639, 0.715_168_7, 0.072_192_32];
const LUMA2020: [f32; 3] = [0.2627, 0.6780, 0.0593];
const HLG_A: f32 = 0.178_832_77;
const HLG_B: f32 = 0.284_668_92;
const HLG_C: f32 = 0.559_910_7;
const PQ: [f32; 5] = [2610.0 / 16384.0, 2523.0 / 32.0, 3424.0 / 4096.0, 2413.0 / 128.0, 2392.0 / 128.0];
const TINY: f32 = 1.175_494_4e-38;

fn prim(rgb: [f32; 3], m: &M3) -> [f32; 3] {
    std::array::from_fn(|k| (rgb[0] as f64 * m[k][0] + rgb[1] as f64 * m[k][1] + rgb[2] as f64 * m[k][2]) as f32)
}

fn lum(rgb: [f32; 3], w: [f32; 3]) -> f32 {
    rgb[0] * w[0] + rgb[1] * w[1] + rgb[2] * w[2]
}

fn srgb_to_linear(t: f32) -> f32 {
    if t <= 0.04045 { t / 12.92 } else { ((t.max(0.0) + 0.055) / 1.055).powf(2.4) }
}

fn hlg_to_linear(t: f32) -> f32 {
    if t <= 0.5 { t * t / 3.0 } else { (((t.max(0.5) - HLG_C) / HLG_A).exp() + HLG_B) / 12.0 }
}

fn hlg_oetf(v: f32) -> f32 {
    if v <= 1.0 / 12.0 { (3.0 * v.max(0.0)).sqrt() } else { HLG_A * (12.0 * v.max(1.0 / 12.0) - HLG_B).ln() + HLG_C }
}

fn gamut(rgb: [f32; 3], w: [f32; 3]) -> [f32; 3] {
    let l = lum(rgb, w).clamp(0.0, 1.0);
    let (mn, mx) = (rgb[0].min(rgb[1]).min(rgb[2]), rgb[0].max(rgb[1]).max(rgb[2]));
    let up = (1.0 - l) / (mx - l).max(TINY);
    let lo = l / (l - mn).max(TINY);
    let sat = up.min(lo).clamp(0.0, 1.0);
    let inside = mn >= -1e-5 && mx <= 1.00001;
    rgb.map(|c| (if inside { c } else { l + (c - l) * sat }).clamp(0.0, 1.0))
}

/// The tone map of Convert Color Space: the whole picture's brightest decides.
fn tonemap(px: &mut [[f32; 3]], w: [f32; 3]) {
    let peak = px.iter().map(|p| lum(*p, w).max(0.0)).fold(0.0f32, f32::max).max(1.0);
    if peak <= 1.0001 {
        return;
    }
    for p in px.iter_mut() {
        let l = lum(*p, w).max(0.0);
        let s = (1.0 + l / (peak * peak)) / (1.0 + l);
        *p = p.map(|c| c * s);
    }
}

fn pixels3(f: &F) -> Vec<[f32; 3]> {
    (0..f.w * f.h).map(|i| [f.d[i * f.c], f.d[i * f.c + 1], f.d[i * f.c + 2]]).collect()
}

fn with_rgb(f: &F, px: &[[f32; 3]]) -> F {
    let mut o = f.clone();
    for (i, p) in px.iter().enumerate() {
        o.d[i * f.c..i * f.c + 3].copy_from_slice(p);
    }
    o
}

/// Convert Image Color Space: through display-linear Rec.2020 in nits.
pub fn color_space(f: &F, source: &str, dest: &str) -> Result<F, String> {
    if source == dest {
        return Ok(f.clone());
    }
    let mut px = pixels3(f);
    let to = |v: f32| v * 203.0;
    for p in px.iter_mut() {
        *p = match source {
            "sRGB" => prim(p.map(srgb_to_linear), &M709_TO_2020).map(to),
            "linear" => prim(*p, &M709_TO_2020).map(to),
            "linear ACEScg" => prim(*p, &MACESCG_TO_2020).map(to),
            "HDR LogC3" => {
                let lin = p.map(|v| {
                    let v = v.clamp(0.0, 1.0);
                    let l = if v >= 5.367_655 * 0.010_591 + 0.092_809 { (10f32.powf((v - 0.385_537) / 0.247_190) - 0.052_272) / 5.555_556 } else { (v - 0.092_809) / 5.367_655 };
                    l.max(0.0)
                });
                prim(lin, &M709_TO_2020).map(to)
            }
            "HDR ACEScct" => prim(p.map(|v| if v > 0.155_251_14 { (v * 17.52 - 9.72).exp2() } else { (v - 0.072_905_53) / 10.540_238 }), &MACESCG_TO_2020).map(to),
            "HDR" => {
                let s = p.map(hlg_to_linear);
                let l = lum(s, LUMA2020).max(0.0);
                s.map(|c| c * (l.powf(0.2) * 1000.0))
            }
            "HDR PQ" => p.map(|v| {
                let q = (v.max(0.0).ln() / PQ[1]).exp_m1();
                ((q + (1.0 - PQ[2])).max(0.0) / ((PQ[3] - PQ[4]) - PQ[4] * q)).powf(1.0 / PQ[0]) * 10000.0
            }),
            s => return Err(format!("不认得色彩空间 {s}")),
        };
    }
    match dest {
        "linear" => px.iter_mut().for_each(|p| *p = prim(p.map(|c| c / 203.0), &M2020_TO_709)),
        "linear ACEScg" => px.iter_mut().for_each(|p| *p = prim(p.map(|c| c / 203.0), &M2020_TO_ACESCG)),
        "HDR LogC3" => px.iter_mut().for_each(|p| {
            let v = prim(p.map(|c| c / 203.0), &M2020_TO_709).map(|c| c.max(0.0));
            *p = v.map(|v| (if v >= 0.010_591 { 0.247_190 * (5.555_556 * v + 0.052_272).log10() + 0.385_537 } else { 5.367_655 * v + 0.092_809 }).clamp(0.0, 1.0));
        }),
        "HDR ACEScct" => px.iter_mut().for_each(|p| {
            let v = prim(p.map(|c| c / 203.0), &M2020_TO_ACESCG);
            *p = v.map(|v| if v > 0.0078125 { (v.max(0.0078125).log2() + 9.72) / 17.52 } else { 10.540_238 * v + 0.072_905_53 });
        }),
        "sRGB" => {
            px.iter_mut().for_each(|p| *p = prim(p.map(|c| c / 203.0), &M2020_TO_709));
            tonemap(&mut px, LUMA709);
            px.iter_mut().for_each(|p| *p = gamut(*p, LUMA709).map(|v| if v <= 0.003_130_8 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }));
        }
        "HDR" => {
            px.iter_mut().for_each(|p| *p = p.map(|c| (c / 1000.0).max(0.0)));
            if source == "HDR PQ" {
                tonemap(&mut px, LUMA2020);
            }
            px.iter_mut().for_each(|p| {
                let l = lum(*p, LUMA2020).max(TINY);
                let mut v = p.map(|c| c * l.powf(1.0 / 1.2 - 1.0));
                if source == "HDR PQ" {
                    v = gamut(v, LUMA2020);
                }
                *p = v.map(hlg_oetf);
            });
        }
        "HDR PQ" => px.iter_mut().for_each(|p| {
            *p = p.map(|c| {
                let q = (c.max(0.0) / 10000.0).powf(PQ[0]);
                let q = ((PQ[2] - 1.0) + (PQ[3] - PQ[4]) * q) / (1.0 + PQ[4] * q);
                (q.ln_1p() * PQ[1]).exp()
            })
        }),
        d => return Err(format!("不认得色彩空间 {d}")),
    }
    Ok(with_rgb(f, &px))
}

/// Convert SDR to HDR (Lottes): sRGB in, Rec.2020 HLG out.
pub fn sdr_to_hdr(f: &F, target: f32) -> F {
    const P: [f32; 22] = [
        -0.151_745_65,
        -1.465_687_4,
        -0.266_320_6,
        -1.113_671_8,
        -2.938_028,
        -2.948_824,
        -2.973_761_3,
        -2.978_893_8,
        -2.991_618_4,
        -2.956_256,
        -2.810_376,
        -2.666_443_6,
        -2.584_222_3,
        -2.532_898_2,
        -2.458_465,
        -2.309_132,
        -2.216_365,
        -2.167_824_3,
        -2.096_169,
        -2.062_468_8,
        -2.130_614_5,
        0.5,
    ];
    let t = (target > 0.0).then_some(target);
    let sig = |x: f32| 1.0 / (1.0 + (-x).exp());
    let softplus = |x: f32| (1.0 + x.exp()).ln();
    let (a, d, peak, c) = (0.7 + 0.6 * sig(P[0]), 0.5 + 2.0 * sig(P[1]), 1.0 + 7.0 * sig(P[2]), 0.5 + 2.0 * sig(P[3]));
    let mut knots = [0f32; 17];
    let mut acc = 0.0;
    for (k, kn) in knots.iter_mut().enumerate() {
        acc += softplus(P[4 + k]);
        *kn = acc;
    }
    let blend = P[21].clamp(0.0, 1.0);
    let pk = 1000f64.max(t.unwrap_or(0.0) as f64);
    let gamma = (1.2 + 0.42 * (pk / 1000.0).log10()) as f32;
    let px: Vec<[f32; 3]> = pixels3(f)
        .into_iter()
        .map(|p| {
            let rgb = p.map(|v| srgb_to_linear(v.clamp(0.0, 1.0)));
            let y = lum(rgb, [0.2126, 0.7152, 0.0722]);
            let sy = y.max(1e-6);
            let expanded = sy.powf(a) / ((1.0 / peak - c) * sy.powf(a * d) + c).max(1e-5);
            let rgain = (expanded / sy).max(1e-3).log2().clamp(-1.0, 3.5);
            let x = y.clamp(0.0, 1.0).sqrt() * 16.0;
            let i = (x.trunc() as usize).min(15);
            let cgain = knots[i] + (x - i as f32) * (knots[i + 1] - knots[i]);
            let gain = blend * rgain + (1.0 - blend) * cgain;
            let mut hdr = prim(rgb, &M709_TO_2020).map(|v| v * gain.exp2());
            if let Some(t) = t {
                let wg = blend * peak.log2().clamp(-1.0, 3.5) + (1.0 - blend) * knots[16];
                let (sw, tw) = (wg.exp2(), t / 203.0);
                let yh = lum(hdr, LUMA2020);
                let k = (1.0 + (1.0 / tw - 1.0 / sw) * yh).max(1e-6);
                hdr = hdr.map(|v| v / k);
            }
            let disp = hdr.map(|v| v.max(0.0) * (203.0 / pk as f32));
            let l = lum(disp, LUMA2020);
            disp.map(|v| (v * l.max(1e-12).powf(1.0 / gamma - 1.0)).clamp(0.0, 1.0)).map(|s| if s <= 1.0 / 12.0 { (3.0 * s).sqrt() } else { HLG_A * (12.0 * s - HLG_B).max(1e-12).ln() + HLG_C })
        })
        .collect();
    with_rgb(f, &px)
}

// ---------------------------------------------------------------- Text Overlay

/// Draw Text Overlay: the text wrapped to the picture, shrunk till it fits, at the top or bottom.
fn text_overlay(ctx: &mut fluent::TextCtx, img: &RgbaImage, p: &Params) -> Result<RgbaImage, String> {
    let text = str_of(p, "text").replace("\\n", "\n").replace("\\t", "\t");
    if text.trim().is_empty() {
        return Ok(img.clone());
    }
    let col = str_of(p, "font_color");
    let rgb = parse_color(if col.trim().is_empty() { "#ffffff" } else { &col })?;
    let outline = p.get("outline").and_then(Value::as_bool).unwrap_or(true);
    let (w, h) = (img.width() as f32, img.height() as f32);
    let margin = (0.01 * w.min(h)).round_ties_even();
    let (max_w, max_h) = ((w - 2.0 * margin).max(1.0), (h - 2.0 * margin).max(1.0));
    let mut size = ((num_of(p, "font_size") as f32 / 100.0 * h).round_ties_even()).max(1.0);
    let floor = size.min((0.02 * h).round_ties_even().max(10.0));
    let ty = |size: f32| fluent::TypeStyle { size, line: size * 1.2, weight: fluent::Weight::Regular, mono: false, italic: false, serif: false };
    let (lines, size) = loop {
        let t = ty(size);
        let width = |ctx: &mut fluent::TextCtx, s: &str| ctx.line(s, &t, fluent::Color::rgb(0xffffff)).width;
        let lines = wrap(ctx, &text, max_w, &width);
        let block = lines.len() as f32 * size * 1.2;
        if block <= max_h || size <= floor {
            break (lines, size);
        }
        size = floor.max((size * 0.9).floor());
    };
    let t = ty(size);
    let stroke = if outline { ((size * 0.04).round_ties_even()).max(1.0) as i32 } else { 0 };
    let pitch = size * 1.2;
    let block = lines.len() as f32 * pitch;
    let top = if str_of(p, "position") == "下" { h - margin - block } else { margin };
    let mut out = F::with(img, 4);
    let has_alpha = img.pixels().any(|q| q[3] != 255);
    for (k, line) in lines.iter().enumerate() {
        let Some((px, lw, lh)) = ctx.rasterize_line(line, &t, rgb) else { continue };
        let x0 = match ALIGNS.iter().position(|a| *a == str_of(p, "align")).unwrap_or(0) {
            0 => margin,
            1 => (w - lw as f32) / 2.0,
            _ => w - margin - lw as f32,
        };
        let y0 = top + k as f32 * pitch + (pitch - lh as f32) / 2.0;
        // (the outline: the glyphs' coverage grown by the stroke, black under the text)
        let cov = |x: i32, y: i32| if x < 0 || y < 0 || x >= lw as i32 || y >= lh as i32 { 0.0 } else { px[((y as u32 * lw + x as u32) * 4 + 3) as usize] as f32 / 255.0 };
        for y in -stroke..lh as i32 + stroke {
            for x in -stroke..lw as i32 + stroke {
                let (dx, dy) = ((x0 + x as f32).round() as i64, (y0 + y as f32).round() as i64);
                if dx < 0 || dy < 0 || dx >= w as i64 || dy >= h as i64 {
                    continue;
                }
                let a_text = cov(x, y);
                let mut a_line = 0f32;
                if stroke > 0 {
                    for sy in -stroke..=stroke {
                        for sx in -stroke..=stroke {
                            if sx * sx + sy * sy <= stroke * stroke {
                                a_line = a_line.max(cov(x + sx, y + sy));
                            }
                        }
                    }
                }
                let a = a_text.max(a_line);
                if a <= 0.0 {
                    continue;
                }
                let fill: [f32; 3] = std::array::from_fn(|c| (rgb[c] as f32 / 255.0) * a_text / a.max(1e-6));
                let (ux, uy) = (dx as usize, dy as usize);
                let da = out.at(ux, uy, 3);
                if has_alpha {
                    let oa = a + (1.0 - a) * da;
                    for c in 0..3 {
                        let v = fill[c] * a + (1.0 - a) * out.at(ux, uy, c) * da;
                        out.set(ux, uy, c, if oa > 1e-5 { v / oa } else { 0.0 });
                    }
                    out.set(ux, uy, 3, oa);
                } else {
                    for c in 0..3 {
                        out.set(ux, uy, c, out.at(ux, uy, c) * (1.0 - a) + fill[c] * a);
                    }
                }
            }
        }
    }
    Ok(out.img())
}

/// ComfyUI's wrap_text: words by width, an over-long word broken by characters.
fn wrap(ctx: &mut fluent::TextCtx, text: &str, max_w: f32, width: &dyn Fn(&mut fluent::TextCtx, &str) -> f32) -> Vec<String> {
    let mut lines = Vec::new();
    for raw in text.split('\n') {
        let words: Vec<&str> = raw.split_whitespace().collect();
        if words.is_empty() {
            lines.push(String::new());
            continue;
        }
        let mut current = String::new();
        for word in words {
            let mut word: String = word.to_owned();
            while width(ctx, &word) > max_w && word.chars().count() > 1 {
                let chars: Vec<char> = word.chars().collect();
                let mut cut = 1;
                while cut < chars.len() && width(ctx, &chars[..cut + 1].iter().collect::<String>()) <= max_w {
                    cut += 1;
                }
                if !current.is_empty() {
                    lines.push(std::mem::take(&mut current));
                }
                lines.push(chars[..cut].iter().collect());
                word = chars[cut..].iter().collect();
            }
            let cand = if current.is_empty() { word.clone() } else { format!("{current} {word}") };
            if current.is_empty() || width(ctx, &cand) <= max_w {
                current = cand;
            } else {
                lines.push(std::mem::replace(&mut current, word));
            }
        }
        if !current.is_empty() {
            lines.push(current);
        }
    }
    lines
}

// ---------------------------------------------------------------- files

/// Save Animated WEBP / PNG: all the pictures in one file in the outputs folder.
fn save_animated(imgs: &[RgbaImage], p: &Params, dirs: &Dirs) -> Result<LocalOut, String> {
    let prefix = str_of(p, "prefix");
    let prefix = if prefix.trim().is_empty() { "Korat".to_owned() } else { prefix };
    let fps = num_of(p, "fps").max(0.01);
    let delay_ms = (1000.0 / fps) as u32;
    let (w, h) = imgs[0].dimensions();
    let frames: Vec<RgbaImage> = imgs.iter().map(|i| if i.dimensions() == (w, h) { i.clone() } else { ops::scale(i, ops::method("bilinear"), w, h, true) }).collect();
    let png = str_of(p, "format") == "png";
    let path = crate::outputs::next_output(&dirs.outputs, &prefix, if png { "png" } else { "webp" });
    if png {
        let file = std::fs::File::create(&path).map_err(|e| format!("没能保存：{e}"))?;
        let mut enc = ::png::Encoder::new(std::io::BufWriter::new(file), w, h);
        enc.set_color(::png::ColorType::Rgba);
        enc.set_depth(::png::BitDepth::Eight);
        enc.set_compression(match num_of(p, "compress_level") as u32 {
            0..=2 => ::png::Compression::Fast,
            3..=6 => ::png::Compression::Default,
            _ => ::png::Compression::Best,
        });
        if frames.len() > 1 {
            enc.set_animated(frames.len() as u32, 0).map_err(|e| e.to_string())?;
            enc.set_frame_delay(delay_ms.min(u16::MAX as u32) as u16, 1000).map_err(|e| e.to_string())?;
        }
        let mut wr = enc.write_header().map_err(|e| format!("没能保存：{e}"))?;
        for f in &frames {
            wr.write_image_data(f.as_raw()).map_err(|e| format!("没能保存：{e}"))?;
        }
        wr.finish().map_err(|e| format!("没能保存：{e}"))?;
    } else {
        let bin = ffmpeg().ok_or("存 WebP 动图要 ffmpeg：装上它（如 brew install ffmpeg）")?;
        let dir = std::env::temp_dir().join(format!("korat-anim-{}-{}", std::process::id(), fastrand::u64(..)));
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        for (i, f) in frames.iter().enumerate() {
            f.save(dir.join(format!("f{i:05}.png"))).map_err(|e| e.to_string())?;
        }
        let method = match str_of(p, "webp_method").as_str() {
            "最快" => "0",
            "最慢" => "6",
            _ => "4",
        };
        let lossless = p.get("lossless").and_then(Value::as_bool).unwrap_or(true);
        let mut c = crate::proc::command(&bin);
        c.args(["-v", "error", "-nostdin", "-y", "-framerate", &format!("{fps}")]).arg("-i").arg(dir.join("f%05d.png"));
        c.args(["-c:v", "libwebp_anim", "-loop", "0", "-lossless", if lossless { "1" } else { "0" }, "-quality", &format!("{}", num_of(p, "quality")), "-compression_level", method]);
        c.args(["-pix_fmt", if lossless { "bgra" } else { "yuva420p" }]);
        let res = c.arg(&path).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped()).output();
        let _ = std::fs::remove_dir_all(&dir);
        let res = res.map_err(|e| format!("ffmpeg：{e}"))?;
        if !res.status.success() {
            return Err(format!("ffmpeg 没能存 WebP：{}", String::from_utf8_lossy(&res.stderr).trim()));
        }
    }
    crate::outputs::touch();
    let shown = vec![picture(&frames[0], Some(path), None)];
    Ok(LocalOut { outs: Vec::new(), shown, texts: Vec::new() })
}

const IMAGE_EXTS: &[&str] = &["png", "jpg", "jpeg", "webp"];

fn is_image(p: &Path) -> bool {
    p.extension().is_some_and(|e| IMAGE_EXTS.contains(&e.to_string_lossy().to_lowercase().as_str()))
}

/// Load Image-Text (from Folder): the pictures of a folder of the inputs folder (and of its "N_name" folders, N times:
/// kohya's layout), each with the text of the .txt of its name ("" without one).
fn load_folder(inputs: &Path, folder: &str) -> Result<LocalOut, String> {
    if folder.trim().is_empty() {
        return Err("选一个文件夹（输入文件夹里的子文件夹）".into());
    }
    let dir = inputs.join(folder);
    if !dir.starts_with(inputs) || folder.contains("..") {
        return Err(format!("文件夹「{folder}」不在输入文件夹里"));
    }
    let list = |d: &Path| -> Vec<PathBuf> {
        let mut v: Vec<PathBuf> = std::fs::read_dir(d).map(|r| r.filter_map(|e| e.ok().map(|e| e.path())).collect()).unwrap_or_default();
        v.sort();
        v
    };
    let mut files = Vec::new();
    for p in list(&dir) {
        if is_image(&p) {
            files.push(p);
        } else if p.is_dir() {
            let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            let head = name.split('_').next().unwrap_or("");
            let repeat = if !head.is_empty() && head.chars().all(|c| c.is_ascii_digit()) { head.parse().unwrap_or(1) } else { 1 };
            let inner: Vec<PathBuf> = list(&p).into_iter().filter(|f| is_image(f)).collect();
            for _ in 0..repeat {
                files.extend(inner.iter().cloned());
            }
        }
    }
    if files.is_empty() {
        return Err(format!("{} 里没有图", dir.display()));
    }
    let mut imgs = Vec::new();
    let mut texts = Vec::new();
    for f in &files {
        let img = image::open(f).map_err(|e| format!("读不了 {}：{e}", f.display()))?.to_rgb8();
        imgs.push(image::DynamicImage::ImageRgb8(img).to_rgba8());
        texts.push(std::fs::read_to_string(f.with_extension("txt")).map(|t| t.trim().to_owned()).unwrap_or_default());
    }
    out(vec![image_out(imgs), Some(Data::Text(texts))])
}

/// Save Image-Text (to Folder): PNGs into a folder of the outputs folder (`<prefix>_00000.png` …, or numbered after what
/// is there), each text into the .txt of its name.
fn save_folder(imgs: &[RgbaImage], texts: Option<&[String]>, p: &Params, outputs: &Path) -> Result<LocalOut, String> {
    let folder = str_of(p, "folder_name");
    let folder = if folder.trim().is_empty() { "dataset".to_owned() } else { folder };
    if folder.contains("..") || Path::new(&folder).is_absolute() {
        return Err(format!("文件夹「{folder}」不在输出文件夹里"));
    }
    let dir = outputs.join(&folder);
    std::fs::create_dir_all(&dir).map_err(|e| format!("建不了 {}：{e}", dir.display()))?;
    let prefix = str_of(p, "filename_prefix");
    let prefix = if prefix.trim().is_empty() { "image".to_owned() } else { prefix };
    let overwrite = str_of(p, "mode") != "递增";
    let mut names = Vec::new();
    for (i, img) in imgs.iter().enumerate() {
        let path = if overwrite { dir.join(format!("{prefix}_{i:05}.png")) } else { crate::outputs::next_output(&dir, &prefix, "png") };
        img.save(&path).map_err(|e| format!("没能保存：{e}"))?;
        names.push(path);
    }
    if let Some(t) = texts {
        for (path, cap) in names.iter().zip(t) {
            std::fs::write(path.with_extension("txt"), cap).map_err(|e| format!("没能保存文本：{e}"))?;
        }
    }
    crate::outputs::touch();
    let shown = imgs.iter().zip(&names).take(16).map(|(i, path)| picture(i, Some(path.clone()), None)).collect();
    Ok(LocalOut { outs: Vec::new(), shown, texts: Vec::new() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folders_save_and_load_with_captions_and_repeats() {
        let root = std::env::temp_dir().join(format!("korat-folder-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let p: Params = [("folder_name", "set"), ("filename_prefix", "pic"), ("mode", "覆盖")].into_iter().map(|(k, v)| (k.to_owned(), Value::from(v))).collect();
        let imgs = [img(4, 3, |_, _| [255, 0, 0, 255]), img(5, 2, |_, _| [0, 0, 255, 255])];
        save_folder(&imgs, Some(&["red".to_owned(), "blue".to_owned()]), &p, &root).unwrap();
        assert_eq!(std::fs::read_to_string(root.join("set/pic_00001.txt")).unwrap(), "blue");
        // (a kohya "3_name" folder inside: its pictures three times)
        std::fs::create_dir_all(root.join("set/3_more")).unwrap();
        imgs[0].save(root.join("set/3_more/x.png")).unwrap();
        let o = load_folder(&root, "set").unwrap();
        let (Some(Data::Image(v)), Some(Data::Text(t))) = (&o.outs[0], &o.outs[1]) else { panic!() };
        assert_eq!(v.len(), 5);
        assert_eq!(t, &["", "", "", "red", "blue"].map(str::to_owned));
        assert!(load_folder(&root, "../x").is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    fn img(w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 4]) -> RgbaImage {
        RgbaImage::from_fn(w, h, |x, y| Rgba(f(x, y)))
    }

    #[test]
    fn numpy_random_state_draws_as_numpy() {
        // (np.random.seed(0); np.random.randint(0, 100, 3) → [44, 47, 64]; np.random.seed(1); permutation(5) → [2, 1, 4, 0, 3])
        let mut r = Mt::new(0);
        assert_eq!([r.randint(100), r.randint(100), r.randint(100)], [44, 47, 64]);
        assert_eq!(Mt::new(1).permutation(5), vec![2, 1, 4, 0, 3]);
    }

    #[test]
    fn tiles_cover_and_merge_back() {
        let t = tile_grid(1000, 600, 512, 512, 128);
        assert_eq!(t, vec![(0, 0, 512, 512), (384, 0, 896, 512), (488, 0, 1000, 512), (0, 88, 512, 600), (384, 88, 896, 600), (488, 88, 1000, 600)]);
        let src = img(300, 200, |x, y| [(x % 256) as u8, (y % 256) as u8, 7, 255]);
        let tiles: Vec<RgbaImage> = tile_grid(300, 200, 128, 128, 32).into_iter().map(|(a, b, c, d)| image::imageops::crop_imm(&src, a as u32, b as u32, (c - a) as u32, (d - b) as u32).to_image()).collect();
        let merged = merge_tiles(&tiles, 300, 200, 32);
        let diff = merged.pixels().zip(src.pixels()).map(|(a, b)| (0..4).map(|c| (a[c] as i32 - b[c] as i32).abs()).max().unwrap_or(0)).max().unwrap_or(0);
        assert!(diff <= 1, "{diff}");
    }

    #[test]
    fn morphology_windows_as_kornias() {
        let mut f = F::new(7, 5, 3, 0.0);
        f.set(3, 2, 0, 1.0);
        let d = morphology(&f, 1, 3);
        assert_eq!((0..5).flat_map(|y| (0..7).map(move |x| (x, y))).filter(|(x, y)| d.at(*x, *y, 0) == 1.0).count(), 9);
        let e = morphology(&d, 0, 3);
        assert_eq!(e.at(3, 2, 0), 1.0);
        assert_eq!(e.at(2, 2, 0), 0.0);
        // (an even kernel: the window is x − 2 … x + 1, so the pixel at 3 reaches 2 … 5)
        let d2 = morphology(&f, 1, 4);
        assert_eq!((d2.at(1, 2, 0), d2.at(2, 2, 0), d2.at(5, 2, 0), d2.at(6, 2, 0)), (0.0, 1.0, 1.0, 0.0));
    }

    #[test]
    fn canny_finds_a_square_edge() {
        let f = F::of(&img(32, 32, |x, y| if (8..24).contains(&x) && (8..24).contains(&y) { [255, 255, 255, 255] } else { [0, 0, 0, 255] }));
        let e = canny(&f, 0.4, 0.8);
        assert!(e.iter().all(|v| *v == 0.0 || *v == 1.0));
        assert!(e[16 * 32 + 8] == 1.0 || e[16 * 32 + 7] == 1.0);
        assert_eq!(e[16 * 32 + 16], 0.0);
        assert_eq!(e[2 * 32 + 2], 0.0);
    }

    #[test]
    fn pad_and_sharpen_as_comfyuis() {
        let base = img(4, 2, |x, _| [x as u8 * 60, 0, 0, 255]);
        let p: Params = [("padding_type", "补到倍数"), ("padding_style", "镜像")].into_iter().map(|(k, v)| (k.to_owned(), Value::from(v))).chain([("multiple".to_owned(), Value::from(3))]).collect();
        let o = pad_image(&base, &p).unwrap();
        assert_eq!(o.dimensions(), (6, 3));
        // (left 1: mirrored without the edge, so column 1 of the picture)
        assert_eq!(o[(0, 1)][0], 60);
        let f = F::of(&base);
        assert_eq!(sharpen(&f, 1, 1.0, 0.0).img(), base);
        let flat = F::new(5, 5, 3, 0.25);
        assert!(blur(&flat, 2, 1.0).d.iter().all(|v| (v - 0.25).abs() < 1e-6));
    }

    #[test]
    fn porter_duff_src_over_is_plain_compositing() {
        let s = img(2, 1, |_, _| [255, 0, 0, 255]);
        let d = img(2, 1, |_, _| [0, 0, 255, 255]);
        let sa = GrayImage::from_fn(2, 1, |x, _| Luma([if x == 0 { 0 } else { 255 }]));
        let da = GrayImage::new(2, 1);
        let (o, m) = porter_duff(&s, &sa, &d, &da, 16);
        assert_eq!((o[(0, 0)].0, o[(1, 0)].0), ([255, 0, 0, 255], [0, 0, 255, 255]));
        assert_eq!(m.as_raw(), &vec![0, 0]);
    }

    #[test]
    fn color_spaces_round_trip() {
        let f = F::of(&img(8, 1, |x, _| [x as u8 * 30, 128, 255 - x as u8 * 30, 255]));
        for cs in ["linear", "linear ACEScg", "HDR LogC3", "HDR ACEScct", "HDR PQ"] {
            let there = color_space(&f, "sRGB", cs).unwrap();
            let back = color_space(&there, cs, "sRGB").unwrap();
            let worst = back.d.iter().zip(&f.d).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(worst < 0.02, "{cs}: {worst}");
        }
        assert!(sdr_to_hdr(&f, 650.0).d.iter().all(|v| (0.0..=1.0).contains(v)));
    }

    #[test]
    fn quantize_keeps_few_colors_and_transfer_matches_reference() {
        let src = img(16, 16, |x, y| [(x * 16) as u8, (y * 16) as u8, 128, 255]);
        for d in 0..4 {
            let q = quantize(&src, 4, d);
            let colors: std::collections::HashSet<[u8; 4]> = q.pixels().map(|p| p.0).collect();
            assert!(colors.len() <= 4, "{d}: {}", colors.len());
        }
        let target = img(8, 8, |x, _| [x as u8 * 10, 50, 50, 255]);
        let reference = img(8, 8, |x, _| [200, x as u8 * 20, 100, 255]);
        for m in 0..3 {
            let o = color_transfer(&[target.clone()], &[reference.clone()], m, 0, 0, 1.0);
            let mean = |i: &RgbaImage, c: usize| i.pixels().map(|p| p[c] as f32).sum::<f32>() / 64.0;
            assert!((mean(&o[0], 0) - 200.0).abs() < 12.0, "{m}: {}", mean(&o[0], 0));
        }
        assert_eq!(color_transfer(&[target.clone()], &[reference], 0, 0, 0, 0.0)[0], target);
    }

    #[test]
    fn crop_to_mask_frames_the_subject() {
        let src = img(64, 64, |x, y| if (20..40).contains(&x) && (10..30).contains(&y) { [255, 0, 0, 255] } else { [0, 255, 0, 255] });
        let m = GrayImage::from_fn(64, 64, |x, y| Luma([if (20..40).contains(&x) && (10..30).contains(&y) { 255 } else { 0 }]));
        let o = crop_to_mask(&src, &m, 64, 64, 1.0, 0, [0, 0, 255]);
        assert_eq!(o.dimensions(), (64, 64));
        let c = o[(32, 32)];
        assert!(c[0] > 200 && c[1] < 60, "{c:?}");
    }
}
