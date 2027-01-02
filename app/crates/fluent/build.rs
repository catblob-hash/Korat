//! For the web page (feature `web`): the shaders of `src/shaders.wgsl` as WebGL 2 takes them, a program a pair of entry points, in
//! `shaders.json`. What they read has the same names in every program: the uniforms `Globals`, the textures `mask_atlas`,
//! `color_atlas`, `image_tex`.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/shaders.wgsl");
    #[cfg(feature = "web")]
    web();
}

#[cfg(feature = "web")]
fn web() {
    use naga::back::glsl;
    let source = std::fs::read_to_string("src/shaders.wgsl").unwrap();
    let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty()).validate(&module).unwrap();
    // (the picture is made upside down, as WebGL counts rows: the page's canvas is turned over by its style, `app/web/main.js`)
    let options = glsl::Options { version: glsl::Version::Embedded { version: 300, is_webgl: true }, writer_flags: glsl::WriterFlags::ADJUST_COORDINATE_SPACE, ..Default::default() };
    let write = |stage, entry: &str| {
        let mut out = String::new();
        let pipeline = glsl::PipelineOptions { shader_stage: stage, entry_point: entry.to_owned(), multiview: None };
        let mut writer = glsl::Writer::new(&mut out, &module, &info, &options, &pipeline, Default::default()).unwrap();
        let said = writer.write().unwrap();
        for (handle, name) in &said.uniforms {
            assert_eq!(module.global_variables[*handle].name.as_deref(), Some("globals"));
            out = out.replace(name, "Globals_");
            // (what is in it has one name too)
            out = out.replace("_group_0_binding_0_vs", "globals_").replace("_group_0_binding_0_fs", "globals_");
        }
        for (name, at) in &said.texture_mapping {
            out = out.replace(name, module.global_variables[at.texture].name.as_deref().unwrap());
        }
        out
    };
    let mut json = String::from("{");
    for (i, name) in ["rect", "glyph", "image", "mica"].iter().enumerate() {
        let quoted = |s: String| format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n").replace('\t', " "));
        let (vs, fs) = (write(naga::ShaderStage::Vertex, &format!("{name}_vs")), write(naga::ShaderStage::Fragment, &format!("{name}_fs")));
        json += &format!("{}\"{name}\": [{}, {}]", if i > 0 { ", " } else { "" }, quoted(vs), quoted(fs));
    }
    json += "}";
    std::fs::write(std::path::Path::new(&std::env::var("OUT_DIR").unwrap()).join("shaders.json"), json).unwrap();
}
