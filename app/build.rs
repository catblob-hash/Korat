//! Windows: korat.exe carries its icon (`icons/korat.ico`, made by `Korat-Profile/build.py`) and its version details.
//!
//! The resource file is written here byte by byte and handed to the linker, which reads `.res` files itself
//! (link.exe and lld-link both do), so a build needs no resource compiler: neither on Windows nor when cross-building
//! with cargo-xwin. Other targets get nothing.

use std::path::PathBuf;

const RT_ICON: u16 = 3;
const RT_GROUP_ICON: u16 = 14;
const RT_VERSION: u16 = 16;
/// English (United States), and the code page of the version strings: Unicode
const LANG: u16 = 0x0409;
const CODE_PAGE: u16 = 0x04B0;

mod node_data;

fn main() {
    for dir in ["basic", "api", "words"] {
        println!("cargo:rerun-if-changed=../backend/nodes/{dir}");
    }
    println!("cargo:rerun-if-changed=node_data.rs");
    let nodes = node_data::compose(std::path::Path::new("../backend/nodes"), false);
    let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    std::fs::write(out.join("local-nodes.json"), serde_json::to_vec(&nodes).unwrap()).unwrap();
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var_os("CARGO_FEATURE_DESKTOP").is_some() || std::env::var_os("CARGO_FEATURE_PHONE").is_some() {
        catalog_assets();
    }
    println!("cargo:rerun-if-changed=icons/korat.ico");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() != Ok("msvc") {
        println!("cargo:warning=korat.exe gets no icon: only the MSVC linkers read .res files");
        return;
    }
    let ico = std::fs::read("icons/korat.ico").expect("icons/korat.ico");
    let mut res = Vec::new();
    // (a .res file starts with an empty entry)
    entry(&mut res, 0, 0, 0, 0, &[]);
    let (group, images) = icon_group(&ico);
    for (i, image) in images.iter().enumerate() {
        entry(&mut res, RT_ICON, i as u16 + 1, 0x1010, LANG, image);
    }
    // (group 1: the first one is the program's icon in Explorer; the window asks for it by this number)
    entry(&mut res, RT_GROUP_ICON, 1, 0x1030, LANG, &group);
    entry(&mut res, RT_VERSION, 1, 0x0030, LANG, &version_info());
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("korat.res");
    std::fs::write(&out, res).unwrap();
    println!("cargo:rustc-link-arg-bins={}", out.display());
}

/// Ship the exact previews and excerpts referenced by the bundled official catalog.
/// A digest shared by several repositories occupies space only once.
fn catalog_assets() {
    println!("cargo:rerun-if-changed=../plugins/catalog.json");
    let data = std::fs::read("../plugins/catalog.json").unwrap();
    let catalog: serde_json::Value = serde_json::from_slice(&data).unwrap();
    let mut files = std::collections::BTreeSet::new();
    for p in catalog["plugins"].as_array().unwrap().iter().filter(|p| p["official"] == true) {
        for (field, ext) in [(&p["preview"]["sha256"], "webp"), (&p["preview"]["dark_sha256"], "webp"),
                             (&p["readme_sha256"], "txt")] {
            let Some(hash) = field.as_str() else { continue };
            assert!(hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()));
            files.insert(format!("{hash}.{ext}"));
        }
    }
    let mut assets = String::from("&[\n");
    for file in files {
        let path = format!("../docs/catalog/{file}");
        println!("cargo:rerun-if-changed={path}");
        assets.push_str(&format!("(\"{file}\", include_bytes!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/{path}\")) as &[u8]),\n"));
    }
    assets.push(']');
    std::fs::write(PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("store-assets.rs"), assets).unwrap();
}

/// One resource: its header (type and name as numbers), then the data, padded to four bytes.
fn entry(out: &mut Vec<u8>, kind: u16, name: u16, memory_flags: u16, language: u16, data: &[u8]) {
    out.extend((data.len() as u32).to_le_bytes());
    out.extend(32u32.to_le_bytes());
    for id in [kind, name] {
        out.extend(0xFFFFu16.to_le_bytes());
        out.extend(id.to_le_bytes());
    }
    out.extend(0u32.to_le_bytes()); // data version
    out.extend(memory_flags.to_le_bytes());
    out.extend(language.to_le_bytes());
    out.extend(0u32.to_le_bytes()); // version
    out.extend(0u32.to_le_bytes()); // characteristics
    out.extend(data);
    pad4(out);
}

fn pad4(out: &mut Vec<u8>) {
    while out.len() % 4 != 0 {
        out.push(0);
    }
}

/// An .ico file as resources: the group directory (images numbered from 1) and each image's bytes.
fn icon_group(ico: &[u8]) -> (Vec<u8>, Vec<&[u8]>) {
    let u16_at = |at: usize| u16::from_le_bytes([ico[at], ico[at + 1]]);
    let u32_at = |at: usize| u32::from_le_bytes([ico[at], ico[at + 1], ico[at + 2], ico[at + 3]]) as usize;
    assert!(u16_at(0) == 0 && u16_at(2) == 1, "icons/korat.ico is not an icon file");
    let count = u16_at(4) as usize;
    let mut group = Vec::new();
    group.extend(0u16.to_le_bytes());
    group.extend(1u16.to_le_bytes());
    group.extend((count as u16).to_le_bytes());
    let mut images = Vec::new();
    for i in 0..count {
        let dir = 6 + 16 * i;
        let (size, offset) = (u32_at(dir + 8), u32_at(dir + 12));
        // (width, height, colours, reserved, planes, bit count, byte size: as in the file; then the image's number)
        group.extend(&ico[dir..dir + 12]);
        group.extend((i as u16 + 1).to_le_bytes());
        images.push(&ico[offset..offset + size]);
    }
    (group, images)
}

/// VS_VERSIONINFO: what Explorer's Details tab and the Task Manager show.
fn version_info() -> Vec<u8> {
    let version = env!("CARGO_PKG_VERSION");
    let mut numbers = version.split(['.', '-', '+']).map(|n| n.parse::<u32>().unwrap_or(0));
    let (major, minor, patch) = (numbers.next().unwrap_or(0), numbers.next().unwrap_or(0), numbers.next().unwrap_or(0));
    let mut fixed = Vec::new();
    for value in [
        0xFEEF_04BDu32, // signature
        0x0001_0000,    // structure version
        major << 16 | minor,
        patch << 16,
        major << 16 | minor,
        patch << 16,
        0x3F,        // file flags mask
        0,           // file flags
        0x0004_0004, // VOS_NT_WINDOWS32
        1,           // VFT_APP
        0,
        0,
        0,
    ] {
        fixed.extend(value.to_le_bytes());
    }
    let strings: Vec<Vec<u8>> = [
        ("FileDescription", "Korat"),
        ("FileVersion", version),
        ("InternalName", "korat"),
        ("LegalCopyright", "GPL-3.0-or-later"),
        ("OriginalFilename", "korat.exe"),
        ("ProductName", "Korat"),
        ("ProductVersion", version),
    ]
    .iter()
    .map(|(key, value)| {
        let text = wide(value);
        node(key, &text, (text.len() / 2) as u16, 1, &[])
    })
    .collect();
    let table = node(&format!("{LANG:04X}{CODE_PAGE:04X}"), &[], 0, 1, &strings);
    let string_info = node("StringFileInfo", &[], 0, 1, &[table]);
    let mut translation = Vec::new();
    translation.extend(LANG.to_le_bytes());
    translation.extend(CODE_PAGE.to_le_bytes());
    let var_info = node("VarFileInfo", &[], 0, 1, &[node("Translation", &translation, 4, 0, &[])]);
    node("VS_VERSION_INFO", &fixed, fixed.len() as u16, 0, &[string_info, var_info])
}

/// One block of the version tree: length, value length, type (1 = text), the key, the value, then the children; the
/// value and every child start on a four-byte boundary.
fn node(key: &str, value: &[u8], value_length: u16, kind: u16, children: &[Vec<u8>]) -> Vec<u8> {
    let mut out = vec![0u8; 2];
    out.extend(value_length.to_le_bytes());
    out.extend(kind.to_le_bytes());
    out.extend(wide(key));
    pad4(&mut out);
    out.extend(value);
    for child in children {
        pad4(&mut out);
        out.extend(child);
    }
    let length = (out.len() as u16).to_le_bytes();
    out[..2].copy_from_slice(&length);
    out
}

/// UTF-16, with the closing zero
fn wide(text: &str) -> Vec<u8> {
    text.encode_utf16().chain([0]).flat_map(u16::to_le_bytes).collect()
}
