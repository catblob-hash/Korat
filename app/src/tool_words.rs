//! What Korat's MCP tools say to a model, as keys of the prompt profile (`korat.…`): their parameters' descriptions,
//! one for every input of every kind of node (`korat.input.<kind>.<input>`), and the words of their results and of the
//! calls that could not run. The texts here are the defaults. A tool-description file can give any key its own in its
//! `prompts`, as it does the host's keys: the tools of a conversation of the Agent's speak in the words of its file.
//! Other programs' calls get these. `docs/prompt-keys.json` lists every key with its text (`every_key_is_in_the_list`).
//!
//! What the user wrote in a node (a tool's ID and description) is said as written: no key stands for it.

use std::collections::HashMap;

use crate::graph::{Def, SlotDef, Ty, defs};

/// A tool whose node has no description: this one (empty: none).
pub const TOOL: &str = "korat.tool.description";
/// A parameter: `{node}` (the node it goes into, by its name on the canvas) and `{input}` (that input's own key).
pub const PARAM: &str = "korat.param";
/// A file: `{param}` (what [`PARAM`] made) and how another program gives it.
pub const PARAM_FILE: &str = "korat.param.file";
/// A file, as the Agent gives it: `{param}`.
pub const PARAM_WORKSPACE_FILE: &str = "korat.param.workspace_file";
/// A file that may be a picture, as the Agent gives it (one of its conversation too): `{param}`.
pub const PARAM_PICTURE: &str = "korat.param.picture";
/// An input of a custom API node that says no type: `{param}`.
pub const PARAM_ANY: &str = "korat.param.any";
/// The `output_dir` parameter: `{folder}` (where the results go without it).
pub const PARAM_OUTPUT_DIR: &str = "korat.param.output_dir";
/// The same, for a program that does not tell its workspaces.
pub const PARAM_OUTPUT_DIR_ABSOLUTE: &str = "korat.param.output_dir.absolute";
/// Where a file it made is: `{path}`.
pub const RESULT_FILE: &str = "korat.result.file";
/// A file kept in Korat's outputs that could not be put where the call wants it: `{path}`, `{error}`.
pub const RESULT_NOT_COPIED: &str = "korat.result.not_copied";
/// A file that could not be kept: `{error}`.
pub const RESULT_NOT_SAVED: &str = "korat.result.not_saved";
/// A call whose tool has nothing wired back.
pub const RESULT_NOTHING: &str = "korat.result.nothing";
/// A tool whose workflow is not open: `{workflow}`, `{instance}`.
pub const ERROR_NOT_OPEN: &str = "korat.error.not_open";
/// A tool whose node is switched off: `{workflow}`.
pub const ERROR_OFF: &str = "korat.error.off";
/// A parameter the call did not give that has no value of its own: `{param}`.
pub const ERROR_REQUIRED: &str = "korat.error.required";
/// A value a parameter does not take: `{param}`, `{value}`.
pub const ERROR_NOT_TAKEN: &str = "korat.error.not_taken";
/// An `output_dir` that is no absolute path, of a program that does not tell its workspaces.
pub const ERROR_OUTPUT_DIR: &str = "korat.error.output_dir";
/// A tool that was deleted, or is not the one the model was told of any more.
pub const ERROR_GONE: &str = "korat.error.gone";
/// A call stopped by the user.
pub const ERROR_STOPPED: &str = "korat.error.stopped";

const FIXED: [(&str, &str); 19] = [
    (TOOL, ""),
    (PARAM, "{node} · {input}"),
    (PARAM_FILE, "{param} (a file path on this computer, a file:// or http(s) URL, a data: URL or base64)"),
    (PARAM_WORKSPACE_FILE, "{param} (a file path or URL)"),
    (PARAM_PICTURE, "{param} (a file path, a URL, or [Image #n] of this conversation)"),
    (PARAM_ANY, "{param} (text, a URL or a file path)"),
    (PARAM_OUTPUT_DIR, "Folder to save the results in, absolute or relative to the workspace (default: {folder})"),
    (PARAM_OUTPUT_DIR_ABSOLUTE, "Folder on this computer to save the results in, an absolute path (default: {folder})"),
    (RESULT_FILE, "{path}"),
    (RESULT_NOT_COPIED, "{path} (kept there; it could not be saved in the output folder: {error})"),
    (RESULT_NOT_SAVED, "not saved: {error}"),
    (RESULT_NOTHING, "done (the tool's results are not wired)"),
    (ERROR_NOT_OPEN, "This tool is not running: its workflow “{workflow}” (instance “{instance}”) has to be opened in Korat first."),
    (ERROR_OFF, "This tool is switched off in its workflow “{workflow}”."),
    (ERROR_REQUIRED, "{param} is required"),
    (ERROR_NOT_TAKEN, "{param}: {value} is not what it takes"),
    (ERROR_OUTPUT_DIR, "output_dir: give an absolute path"),
    (ERROR_GONE, "This tool is no longer available."),
    (ERROR_STOPPED, "Stopped by the user."),
];

/// The texts of one call: a tool-description file's, the defaults where it has none.
#[derive(Clone, Debug, Default)]
pub struct Words {
    own: HashMap<String, String>,
}

impl Words {
    /// The defaults.
    pub fn builtin() -> Self {
        Self::default()
    }

    /// The tool-description file `id`'s (as the Agent's host names it; none: the defaults).
    pub fn of(id: Option<&str>) -> Self {
        #[cfg(feature = "desktop")]
        let own = id.map(|id| agent_client::workflow_tools::profile_texts(id, "korat.")).unwrap_or_default();
        // (without the Agent there are no such files)
        #[cfg(not(feature = "desktop"))]
        let own = id.map(|_| HashMap::new()).unwrap_or_default();
        Self { own }
    }

    #[cfg(test)]
    pub fn with(own: &[(&str, &str)]) -> Self {
        Self { own: own.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect() }
    }

    /// The text of `key`: the file's, else the default (`fallback` for an input key no kind of node has any more).
    pub fn text(&self, key: &str, fallback: &str) -> String {
        self.own.get(key).cloned().or_else(|| default(key)).unwrap_or_else(|| fallback.to_owned())
    }

    /// `key`'s text with its `{name}`s filled in, in one pass (a value with braces in it is left as it is).
    pub fn say(&self, key: &str, args: &[(&str, &str)]) -> String {
        fill(&self.text(key, ""), args)
    }
}

fn fill(t: &str, args: &[(&str, &str)]) -> String {
    let mut out = String::with_capacity(t.len());
    let mut rest = t;
    while let Some(i) = rest.find('{') {
        out.push_str(&rest[..i]);
        let tail = &rest[i..];
        match tail.find('}').and_then(|j| args.iter().find(|(k, _)| *k == &tail[1..j]).map(|(_, v)| (j, v))) {
            Some((j, v)) => {
                out.push_str(v);
                rest = &tail[j + 1..];
            }
            None => {
                out.push('{');
                rest = &tail[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// The key of an input of a kind of node, as a tool's parameter going into it is described by.
pub fn input_key(d: &Def, slot: &SlotDef) -> String {
    format!("korat.input.{}.{}", d.key, crate::graph::tool::input_name(slot))
}

/// What an input takes, where its name alone does not tell a model that sees no canvas: `<kind>.<input>`.
const TOLD: [(&str, &str); 24] = [
    ("text-to-speech.audio", "reference audio: 3 to 10 seconds of one speaker, whose voice is cloned"),
    ("text-to-speech.ref_text", "Reference text: the words said in the reference audio"),
    ("text-to-speech.described", "Voice description, in words (a warm, low voice of an old man)"),
    ("text-to-speech.named", "Voice: one of the model's, by its name"),
    ("text-to-speech.manner", "Speaking style, in words (slowly, whispering, cheerful)"),
    ("text-to-speech.language", "Language of the text: a code (en, zh, ja) or its English name"),
    ("move-figure.image", "image of the character"),
    ("move-figure.video", "video whose movements the character follows"),
    ("move-figure.prompt", "What the character looks like and what is behind it"),
    ("move-figure.mask", "mask of the character in the image, one each for several"),
    ("move-figure.mask_video", "mask of who moves in the video, one video each for several"),
    ("move-figure.image_2", "the same character from behind or close up, or the scene with nobody in it"),
    ("segmentation.words", "What to find: short English nouns, commas between several"),
    ("segmentation.merge", "One mask for all (false: a mask for each object)"),
    ("text-gen.together", "Whole batch in one prompt (false: a prompt for each image)"),
    ("text-gen.image_1", "image_1: with several prompts, one image for each"),
    ("load-llm.args", "Startup options of the model, as on a command line: --dense int8/bf16 --ctx 65536 --spec mtp:3 --free-rounding"),
    ("load-model.args", "Startup options of the model, as on a command line: --act int8 (or --act-blocks bf16,int8) --attn int8 --free-rounding"),
    ("load-te.args", "Startup options of the model, as on a command line: --act int8 --free-rounding"),
    ("load-vae.args", "Startup options of the model, as on a command line: --free-rounding"),
    ("load-vision.args", "Startup options of the model, as on a command line: --act int8 --free-rounding"),
    ("load-speech.args", "Startup options of the model, as on a command line: --act int8 --free-rounding"),
    ("load-music-model.args", "Startup options of the model, as on a command line: --act int8 --free-rounding"),
    ("text-gen.args", "Startup options of the answer, as on a command line: --temp 0.7 --top-k 20 --max-tokens 4096 --seed 1 --reasoning-effort off"),
];

/// What an input is, by default: what it takes, else its name in English.
fn input_text(d: &Def, slot: &SlotDef) -> String {
    let at = format!("{}.{}", d.key, crate::graph::tool::input_name(slot));
    if let Some((_, told)) = TOLD.iter().find(|(k, _)| *k == at) {
        return (*told).to_owned();
    }
    let label = slot.widget.and_then(|k| d.widgets.iter().find(|w| w.key() == k)).map(|w| w.label()).unwrap_or(slot.name);
    // (a mask into a picture's place is one more picture)
    let also = slot.also.iter().filter(|t| **t != Ty::Mask).map(|t| t.name());
    std::iter::once(label).chain(also).map(crate::i18n::english).collect::<Vec<_>>().join(" or ")
}

/// The inputs a tool's parameter can go into, with their keys and default texts: every kind of node's but the services'
/// and the old ones' (a file read turns those into others).
fn inputs() -> &'static [(String, String)] {
    static ALL: std::sync::OnceLock<Vec<(String, String)>> = std::sync::OnceLock::new();
    ALL.get_or_init(|| {
        let mut v: Vec<(String, String)> = Vec::new();
        for d in defs().iter().filter(|d| !d.cat.is_empty() && !crate::graph::service_op(d.op)) {
            for slot in d.inputs.iter().filter(|s| s.ty != Ty::Gateway) {
                let key = input_key(d, slot);
                if !v.iter().any(|(k, _)| *k == key) {
                    v.push((key, input_text(d, slot)));
                }
            }
        }
        v
    })
}

/// A key's default text.
pub fn default(key: &str) -> Option<String> {
    if let Some((_, t)) = FIXED.iter().find(|(k, _)| *k == key) {
        return Some((*t).to_owned());
    }
    key.starts_with("korat.input.").then(|| inputs().iter().find(|(k, _)| k == key).map(|(_, t)| t.clone())).flatten()
}

/// Every key with its default text: the fixed ones, then every input's in the order of the kinds of node.
#[cfg(test)]
pub fn all() -> Vec<(String, String)> {
    FIXED.iter().map(|(k, t)| ((*k).to_owned(), (*t).to_owned())).chain(inputs().iter().cloned()).collect()
}

/// The list as `docs/prompt-keys.json` has it: a tool-description file's `prompts`, every key at its default.
#[cfg(test)]
pub fn document() -> String {
    let mut m = serde_json::Map::new();
    for (k, t) in all() {
        m.insert(k, serde_json::Value::String(t));
    }
    let mut s = serde_json::to_string_pretty(&serde_json::json!({"prompts": m})).unwrap_or_default();
    s.push('\n');
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list_path() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/prompt-keys.json")
    }

    /// `docs/prompt-keys.json` is what this build has; `KORAT_WRITE_PROMPT_KEYS=1` writes it anew.
    #[test]
    fn every_key_is_in_the_list() {
        let now = document();
        if std::env::var_os("KORAT_WRITE_PROMPT_KEYS").is_some() {
            std::fs::write(list_path(), &now).unwrap();
        }
        let file = std::fs::read_to_string(list_path()).unwrap_or_default();
        assert!(file == now, "docs/prompt-keys.json is not this build's: run this test again with KORAT_WRITE_PROMPT_KEYS=1");
    }

    #[test]
    fn a_file_gives_its_words_and_the_rest_are_the_defaults() {
        let w = Words::with(&[(PARAM, "{input} ({node})"), ("korat.input.empty-latent.width", "Width in pixels")]);
        assert_eq!(w.say(PARAM, &[("node", "Latent"), ("input", "Width in pixels")]), "Width in pixels (Latent)");
        assert_eq!(w.text("korat.input.empty-latent.width", ""), "Width in pixels");
        assert_eq!(w.say(ERROR_REQUIRED, &[("param", "prompt")]), "prompt is required");
        assert_eq!(Words::builtin().text("korat.input.empty-latent.width", ""), "Width");
        // (what is told of an input is told of one there is)
        for (at, told) in TOLD {
            assert_eq!(Words::builtin().text(&format!("korat.input.{at}"), ""), told);
        }
        // (one pass: a value's braces stay; a name not given stays)
        assert_eq!(fill("{a} {b}", &[("a", "{b}")]), "{b} {b}");
        // (every input has a key, all different, every text in English)
        let all = all();
        let keys: std::collections::HashSet<&String> = all.iter().map(|(k, _)| k).collect();
        assert_eq!(keys.len(), all.len());
        assert!(all.iter().all(|(k, t)| k.is_ascii() && !t.chars().any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c))), "{:?}", all.iter().find(|(_, t)| !t.is_ascii()));
    }
}
