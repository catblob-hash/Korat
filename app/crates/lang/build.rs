//! Puts every language file of `app/lang` into the program: a file more is a language more.

use std::path::Path;

fn main() {
    // Cargo runs build scripts in their package directory. A cached script can be
    // reused across worktrees, so resolve the language files in this checkout.
    let dir = Path::new("../../lang");
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut files: Vec<_> = std::fs::read_dir(dir).expect("app/lang").flatten().map(|f| f.path()).filter(|p| p.extension().is_some_and(|e| e == "json")).collect();
    files.sort();
    let mut out = String::from("&[\n");
    for f in &files {
        println!("cargo:rerun-if-changed={}", f.display());
        let code = f.file_stem().unwrap().to_string_lossy();
        out += &format!("    ({code:?}, include_str!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/\", {f:?}))),\n");
    }
    out += "]\n";
    std::fs::write(Path::new(&std::env::var("OUT_DIR").unwrap()).join("files.rs"), out).unwrap();
}
