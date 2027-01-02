//! The models behind APIs (`nodes/api`) are put into the program, every file of them: `API_MODELS`, `API_PROVIDERS`.

use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("nodes/api");
    let mut code = String::new();
    for (folder, name) in [("models", "API_MODELS"), ("providers", "API_PROVIDERS")] {
        let dir = root.join(folder);
        println!("cargo:rerun-if-changed={}", dir.display());
        let mut files: Vec<PathBuf> = std::fs::read_dir(&dir).expect("nodes/api").map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "json")).collect();
        files.sort();
        code += &format!("const {name}: &[(&str, &str)] = &[\n");
        for f in files {
            code += &format!("    ({:?}, include_str!({:?})),\n", f.file_stem().unwrap().to_str().unwrap(), f);
        }
        code += "];\n";
    }
    std::fs::write(PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("api_models.rs"), code).unwrap();
}
