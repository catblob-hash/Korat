//! The startup options of a language model, in one line as on a command line (startup.rs: `--dense int8/bf16 --ctx 65536 --spec mtp:3 --temp 0.7`). Names are llama.cpp's where it has the
//! option, else korat-llm's; others' names for the same are taken too. Its loader's line has all of them: what the engine is started with (the settings llm.rs makes its arguments of), and what an
//! answer is asked for (the fields of a chat request: openai.rs, asked.rs) where whoever asks does not say. The line of a text generation has only the latter ([`answer`]), and goes before its
//! loader's ([`Said::over`]). What is not written is the model's own. Of an option written twice the last one holds, but for those that add up (`--stop`, `--choice`).

use crate::llm::{self, Effort};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

use crate::startup::{type_of, unknown, Line, Out, COMPRESS, FREE, REPLACE};

/// What an option's value is, and where it goes.
#[derive(Clone, Copy)]
enum To {
    /// a field of the request: a number in this range
    Number(&'static str, f64, f64),
    /// ... a whole one
    Whole(&'static str, i64, i64),
    /// ... true, without a value
    On(&'static str),
    /// ... a text
    Text(&'static str),
    /// ... a list of texts: one more each time (a line each, where `true`)
    More(&'static str, bool),
    /// ... JSON; `true`: as it was written (a schema's keys have an order)
    Json(&'static str, bool),
    Effort,
    /// the types of a part of the model: W, or W/A
    Types(&'static str),
    /// a whole number of the engine's settings
    Own(&'static str, i64, i64),
    Spec,
    SpecFile,
    Lossy,
    Rounding,
    /// compressed first (`true`: and its original deleted)
    Compress(bool),
    Kv,
    Ctx,
    /// korat-llm's own option of that name: a number (whole: `true`)
    Engine(f64, f64, bool),
}
use To::*;

const MOST: i64 = i32::MAX as i64;
/// The options, by their name and others' names for them.
const OPTIONS: &[(&[&str], To)] = &[
    (&["--max-tokens", "--n-predict", "--predict", "-n"], Whole("max_tokens", 1, 131072)),
    (&["--min-tokens"], Whole("min_tokens", 0, MOST)),
    (&["--reasoning-effort"], Effort),
    (&["--reasoning-budget", "--thinking-budget"], Whole("thinking_token_budget", -1, 131072)),
    (&["--temp", "--temperature"], Number("temperature", 0.0, 5.0)),
    (&["--top-p"], Number("top_p", 0.0, 1.0)),
    (&["--top-k"], Whole("top_k", -1, 1000)),
    (&["--min-p"], Number("min_p", 0.0, 1.0)),
    (&["--typical-p", "--typical"], Number("typical_p", 0.0, 1.0)),
    (&["--top-n-sigma", "--top-nsigma"], Number("top_n_sigma", -1.0, 100.0)),
    (&["--xtc-probability"], Number("xtc_probability", 0.0, 1.0)),
    (&["--xtc-threshold"], Number("xtc_threshold", 0.0, 1.0)),
    (&["--dynatemp-range"], Number("dynatemp_range", 0.0, 100.0)),
    (&["--dynatemp-exp", "--dynatemp-exponent"], Number("dynatemp_exponent", 0.0, 100.0)),
    (&["--mirostat"], Whole("mirostat", 0, 2)),
    (&["--mirostat-ent", "--mirostat-tau"], Number("mirostat_tau", 0.0, 100.0)),
    (&["--mirostat-lr", "--mirostat-eta"], Number("mirostat_eta", 0.0, 10.0)),
    (&["--repeat-penalty", "--repetition-penalty"], Number("repetition_penalty", 0.0, 100.0)),
    (&["--presence-penalty"], Number("presence_penalty", -100.0, 100.0)),
    (&["--frequency-penalty"], Number("frequency_penalty", -100.0, 100.0)),
    (&["--repeat-last-n"], Whole("repeat_last_n", -1, MOST)),
    (&["--dry-multiplier"], Number("dry_multiplier", 0.0, 100.0)),
    (&["--dry-base"], Number("dry_base", 1.0, 100.0)),
    (&["--dry-allowed-length"], Whole("dry_allowed_length", 1, 1 << 20)),
    (&["--dry-penalty-last-n"], Whole("dry_penalty_last_n", -1, MOST)),
    (&["--logit-bias"], Json("logit_bias", false)),
    // (beyond 2^53 a number in JSON is another one for the front end)
    (&["--seed", "-s"], Whole("seed", -1, 1 << 53)),
    (&["--stop", "--reverse-prompt", "-r"], More("stop", false)),
    (&["--ignore-eos"], On("ignore_eos")),
    (&["--json-schema", "-j"], Json("json_schema", true)),
    (&["--grammar"], Text("guided_grammar")),
    (&["--regex"], Text("guided_regex")),
    (&["--choice"], More("guided_choice", true)),
    (&["--chat-template-kwargs"], Json("chat_template_kwargs", false)),
    (&["--spec"], Spec),
    (&["--spec-file"], SpecFile),
    (&["--dense"], Types("dense")),
    (&["--experts"], Types("experts")),
    (&["--head"], Types("head")),
    (&["--vision"], Types("vision")),
    (&["--lossy"], Lossy),
    (&[FREE], Rounding),
    (&[COMPRESS], Compress(false)),
    (&[REPLACE], Compress(true)),
    (&["--kv"], Kv),
    (&["--ctx", "--ctx-size", "-c"], Ctx),
    (&["--slots", "--parallel", "-np"], Own("slots", 1, 256)),
    (&["--chunk"], Own("chunk", 256, 65536)),
    (&["--decode-chunk"], Own("decode_chunk", 0, 65536)),
    (&["--dense-vram-gb"], Engine(0.0, 4096.0, false)),
    (&["--vision-vram-gb"], Engine(0.0, 4096.0, false)),
    (&["--expert-ram-gb"], Engine(0.0, 4096.0, false)),
    (&["--prefix-ram-gb"], Engine(0.0, 4096.0, false)),
    (&["--kv-tokens"], Engine(1.0, 1e9, true)),
    (&["--stream-layers"], Engine(0.0, 1000.0, true)),
];

/// The fields a model that is one file on the image engine reads.
const ONE_FILE: &[&str] = &["max_tokens", "temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty", "seed"];

/// What a line says.
#[derive(Default, Debug)]
pub struct Said {
    /// fields of a chat request
    pub body: Map<String, Value>,
    pub effort: Option<Effort>,
    /// the types of the model's parts ("dense.w": "int8", ..)
    pub precision: Map<String, Value>,
    /// the engine's settings ("spec", "slots", ..)
    pub own: Map<String, Value>,
    /// the context it is started with at least
    pub ctx: Option<u32>,
    /// options that go to korat-llm as they are
    pub engine: Vec<String>,
    /// its kernels may round otherwise than their baseline
    pub free: bool,
    /// the model is compressed before it is loaded the first time (whether its original goes then: packing.rs)
    pub compress: Option<bool>,
    /// the options that were written, by their names here
    names: Vec<&'static str>,
}

/// How many tokens a pass a line can have guessed (a model may take fewer).
const GUESSES: u32 = 7;
/// ... with the largest block of a drafter there is (Muse Glimmer's; Qwen's: 7).
const BLOCK: u32 = 15;

fn spec(v: &str) -> bool {
    let (by, n) = v.split_once(':').map_or((v, None), |(by, n)| (by, Some(n)));
    match n {
        None => matches!(by, "off" | "auto" | "mtp" | "dflash"),
        Some(n) => n.parse::<u32>().is_ok_and(|n| n > 0 && (by == "mtp" && n <= GUESSES || by == "dflash" && n <= BLOCK)),
    }
}

const LOSSY: [&str; 3] = ["moe-bf16", llm::GDN_FP16, llm::GEMM_SPLIT];

/// The field of the request an option is, if it is one.
fn field(to: To) -> Option<&'static str> {
    match to {
        Number(f, ..) | Whole(f, ..) | On(f) | Text(f) | More(f, _) | Json(f, _) => Some(f),
        Effort => Some("reasoning_effort"),
        _ => None,
    }
}

/// What holds an answer to a form: one of them does.
const FORMS: [&str; 4] = ["json_schema", "guided_grammar", "guided_regex", "guided_choice"];

fn to_of(name: &str) -> Option<To> {
    OPTIONS.iter().find(|o| o.0[0] == name).map(|o| o.1)
}

/// Reads the line of who asks: what a model is loaded with is its loader's to say.
pub fn answer(text: &str) -> Out<Said> {
    let said = read(text)?;
    match said.names.iter().find(|n| to_of(n).and_then(field).is_none()) {
        Some(name) => Err(format!("{name} 要写在「加载 LLM」的启动参数里：它是加载模型时定下的")),
        None => Ok(said),
    }
}

/// Reads a line of options.
pub fn read(text: &str) -> Out<Said> {
    let mut l = Line { left: text };
    let mut me = Said::default();
    loop {
        l.skip();
        if l.left.is_empty() {
            return Ok(me);
        }
        let written = l.name()?;
        let (names, to) = OPTIONS.iter().find(|o| o.0.contains(&written.as_str())).ok_or_else(|| unknown(&written, &OPTIONS.iter().map(|o| o.0).collect::<Vec<_>>()))?;
        let name = names[0];
        me.names.retain(|n| *n != name);
        me.names.push(name);
        if let On(field) = to {
            me.body.insert((*field).into(), json!(true));
            continue;
        }
        if let Rounding = to {
            me.free = l.on()?;
            continue;
        }
        if let Compress(replace) = *to {
            // (both written: the original goes)
            let on = l.on()?;
            me.compress = if on { Some(replace || me.compress == Some(true)) } else { me.compress.filter(|r| *r != replace) };
            continue;
        }
        if !l.value() {
            return Err(format!("{name} 后面要写值"));
        }
        let one_of = |all: &[&str]| format!("{name} 只能写 {}", all.join(", "));
        let number = |v: &str, lo: f64, hi: f64| v.parse::<f64>().ok().filter(|x| (lo..=hi).contains(x)).ok_or_else(|| format!("{name} 要写 {lo} 到 {hi} 的数"));
        let whole = |v: &str, lo: i64, hi: i64| v.parse::<i64>().ok().filter(|x| (lo..=hi).contains(x)).ok_or_else(|| format!("{name} 要写 {lo} 到 {hi} 的整数"));
        match *to {
            On(_) | Rounding | Compress(_) => {}
            Number(field, lo, hi) => drop(me.body.insert(field.into(), json!(number(&l.word()?, lo, hi)?))),
            Whole(field, lo, hi) => {
                let v = whole(&l.word()?, lo, hi)?;
                // (-1, as elsewhere: none is said)
                if v < 0 && matches!(field, "seed" | "thinking_token_budget") {
                    me.body.remove(field);
                } else {
                    me.body.insert(field.into(), json!(v));
                }
            }
            Text(field) => drop(me.body.insert(field.into(), json!(l.word()?))),
            More(field, lines) => {
                let v = l.word()?;
                let all = me.body.entry(field).or_insert_with(|| json!([])).as_array_mut().expect("a list");
                if lines {
                    all.extend(v.lines().map(str::trim).filter(|x| !x.is_empty()).map(|x| json!(x)));
                } else {
                    all.push(json!(v.replace("\\n", "\n").replace("\\t", "\t")));
                }
            }
            Json(field, raw) => {
                let bad = |e: String| format!("{name} 的 JSON 读不了：{e}");
                let v = l.json().map_err(bad)?;
                let made: Value = serde_json::from_str(&v).map_err(|e| bad(e.to_string()))?;
                if !made.is_object() {
                    return Err(bad("{..}".into()));
                }
                me.body.insert(field.into(), if raw { json!(v) } else { made });
            }
            Effort => {
                let v = l.word()?;
                me.effort = Some(self::Effort::read(&json!(v)).ok_or_else(|| one_of(&["off", "low", "medium", "high", "xhigh"]))?);
            }
            Types(part) => {
                let v = l.word()?;
                let (w, a) = v.split_once('/').map_or((v.as_str(), None), |(w, a)| (w, Some(a)));
                let bad = || format!("{name} 要写权重格式，或者 权重/激活值：bf16, fp16, int8, fp8, int4；GGUF 的权重不转换写 file");
                let w = if w == "file" { None } else { Some(type_of(w).ok_or_else(bad)?) };
                let a = a.map(|a| type_of(a).ok_or_else(bad)).transpose()?;
                for (side, t) in [("w", w), ("a", a)] {
                    let key = format!("{part}.{side}");
                    match t {
                        Some(t) => drop(me.precision.insert(key, json!(t))),
                        None => drop(me.precision.remove(&key)),
                    }
                }
            }
            Own(key, lo, hi) => drop(me.own.insert(key.into(), json!(whole(&l.word()?, lo, hi)?))),
            Spec => {
                let v = l.word()?;
                if !spec(&v) {
                    return Err(format!("--spec 只能写 auto, off, mtp:1 到 mtp:{GUESSES}, dflash:1 到 dflash:{BLOCK}"));
                }
                me.own.insert("spec".into(), json!(v));
            }
            SpecFile => drop(me.own.insert("spec_file".into(), json!(l.word()?))),
            Lossy => {
                let v = l.word()?;
                let all: Vec<&str> = v.split(',').map(str::trim).filter(|x| !x.is_empty()).collect();
                if all.iter().any(|x| !LOSSY.contains(x)) {
                    return Err(one_of(&LOSSY));
                }
                me.own.insert("lossy".into(), json!(all));
            }
            Kv => match l.word()?.as_str() {
                v @ ("vram" | "ram") => drop(me.own.insert("kv".into(), json!(v))),
                v @ ("fp8" | "bf16" | "int4" | "nvfp4") => drop(me.precision.insert("kv.w".into(), json!(v))),
                _ => return Err(one_of(&["vram", "ram", "fp8", "bf16", "int4", "nvfp4"])),
            },
            Ctx => me.ctx = Some(whole(&l.word()?, 256, 1 << 24)? as u32),
            Engine(lo, hi, all) => {
                let v = l.word()?;
                let x = if all { whole(&v, lo as i64, hi as i64)?.to_string() } else { number(&v, lo, hi)?.to_string() };
                if let Some(i) = me.engine.iter().position(|e| e == name) {
                    me.engine.drain(i..i + 2);
                }
                me.engine.extend([name.to_owned(), x]);
            }
        }
    }
}

impl Said {
    fn has(&self, name: &str) -> bool {
        self.names.contains(&name)
    }

    /// The line of who asks, and behind it its model's loader's: what the first has an option for is as it says there, though it only takes it back (`--seed -1`). One form at most.
    pub fn over(self, loader: Said) -> Said {
        let mine: Vec<&str> = self.names.iter().filter_map(|n| to_of(n).and_then(field)).collect();
        let form = mine.iter().any(|f| FORMS.contains(f));
        let mut all = Said { effort: self.effort.or(loader.effort), ..loader };
        all.body.retain(|k, _| !mine.contains(&k.as_str()) && !(form && FORMS.contains(&k.as_str())));
        all.body.extend(self.body);
        all.names.retain(|n| !self.names.contains(n));
        all.names.extend(self.names);
        all
    }

    /// What a model on the image engine (Qwen3-VL) runs at: `had` (its loader's) with the line's, its layers the engine's "te". What it has nothing for is said.
    pub fn on_image_engine(&self, path: &Path, had: &Value) -> Out<Value> {
        let reads = |to: To| match to {
            Number(f, ..) | Whole(f, ..) => ONE_FILE.contains(&f),
            Types(part) => matches!(part, "dense" | "vision"),
            Effort | Rounding | Compress(_) => true,
            _ => false,
        };
        if let Some(name) = self.names.iter().copied().find(|n| !OPTIONS.iter().any(|o| o.0[0] == *n && reads(o.1))) {
            return Err(format!("{name} 用不上：{} 是图像引擎跑的模型（Qwen3-VL），没有这个设置", crate::instance::file_name(path)));
        }
        let mut p = had.as_object().cloned().unwrap_or_default();
        p.extend(self.precision.iter().map(|(k, v)| (k.replace("dense.", "te."), v.clone())));
        if self.free {
            p.extend(["te", "vision"].map(|s| (format!("{s}.rounding"), json!("free"))));
        }
        Ok(Value::Object(p))
    }

    /// As the options of a request: what `more` says (the same fields), where the line does not.
    pub fn opts(&self, mut more: Map<String, Value>) -> Out<crate::openai::ChatOpts> {
        more.extend(self.body.clone());
        let b = Value::Object(more);
        let o = crate::openai::opts_in(&b, b.to_string().as_bytes())?;
        Ok(crate::openai::ChatOpts { effort: self.effort.or(o.effort), ..o })
    }

    /// The settings of the engine with what stood there before (its LoRAs), for this model: what it has nothing for is said, and a drafter's name is its file.
    pub fn settings(&self, dir: &Path, precision: Option<Value>, own: Option<Value>) -> Out<(Option<Value>, Option<Value>)> {
        let can = llm::can(dir);
        let model = dir.file_name().unwrap_or_default().to_string_lossy().into_owned();
        if self.has("--experts") && !can.experts {
            return Err(format!("--experts 用不上：{model} 没有专家层"));
        }
        for name in ["--vision", "--vision-vram-gb"] {
            if self.has(name) && !can.takes.tower {
                return Err(format!("{name} 用不上：{model} 没有视觉编码器"));
            }
        }
        if let Some(k) = self.precision.get("kv.w").and_then(Value::as_str) {
            match &can.kv[..] {
                [] => return Err(format!("--kv {k} 用不上：{model} 的 KV 缓存只有一种格式")),
                [most @ .., last] if !can.kv.iter().any(|f| f == k) => return Err(format!("--kv {k} 用不上：{model} 的 KV 缓存只能是 {} 或 {last}", most.join("、"))),
                _ => {}
            }
        }
        if self.own.contains_key("kv") && can.kv_places.is_empty() {
            return Err(format!("--kv ram 和 vram 用不上：{model} 的 KV 缓存只能放在显存里"));
        }
        let mut set = self.own.clone();
        if let Some(l) = self.own.get("lossy").and_then(Value::as_array) {
            if let Some(x) = l.iter().filter_map(Value::as_str).find(|x| !can.lossy.iter().any(|l| l == x)) {
                return Err(format!("--lossy {x} 用不上：{model} 没有这一项"));
            }
        }
        let beside = llm::drafters(dir);
        if let Some(f) = self.own.get("spec_file").and_then(Value::as_str) {
            let named = |p: &&PathBuf| p.file_name().is_some_and(|n| n.to_string_lossy() == f);
            let at = beside.iter().find(named).cloned().or_else(|| Some(PathBuf::from(f)).filter(|p| p.is_absolute() && (p.exists() || crate::packed::is_file(p))));
            set.insert("spec_file".into(), json!(at.ok_or_else(|| format!("找不到草稿模型 {f}：写模型文件夹里的文件名，或者完整路径"))?));
        }
        if let Some(s) = self.own.get("spec").and_then(Value::as_str) {
            let (by, n) = s.split_once(':').map_or((s, 0), |(by, n)| (by, n.parse::<u32>().unwrap_or(0)));
            let most = can.guesses;
            let named = self.own.contains_key("spec_file");
            if by == "dflash" && beside.is_empty() && !named {
                return Err(format!("--spec dflash 用不上：{model} 旁边没有 DFlash 草稿模型"));
            }
            if by == "mtp" && most == 0 && !named {
                return Err(format!("--spec mtp 用不上：{model} 没有 MTP 层"));
            }
            let most = if by == "dflash" { llm::block_guesses(dir, llm::drafter(dir, set.get("spec_file").and_then(Value::as_str).map(Path::new)).as_deref()) } else { most };
            if most > 0 && n > most {
                return Err(format!("--spec {s}：{model} 最多猜 {most} 个 Token"));
            }
        }
        let mut p = precision.and_then(|p| p.as_object().cloned()).unwrap_or_default();
        p.extend(self.precision.clone());
        let own = if self.free { Some(llm::rounding(own)) } else { own };
        let mut o = own.and_then(|o| o.as_object().cloned()).unwrap_or_default();
        // (what lets its kernels round otherwise is one of these)
        if let (Some(Value::Array(had)), Some(Value::Array(l))) = (o.get("lossy"), set.get_mut("lossy")) {
            let more: Vec<Value> = had.iter().filter(|x| !l.contains(x)).cloned().collect();
            l.extend(more);
        }
        o.extend(set);
        let some = |m: Map<String, Value>| (!m.is_empty()).then_some(Value::Object(m));
        Ok((some(p), some(o)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn why(text: &str) -> String {
        read(text).map(|s| panic!("{text}: {s:?}")).unwrap_err()
    }

    #[test]
    fn a_line_as_on_a_command_line() {
        let s = read("--temp 0.7 --top-k=20\n  --top-p 0.9 # as the card says --temp 2\n--seed 5 -n 512 --reasoning-effort off --ignore-eos --min-p 0.05").unwrap();
        assert_eq!(Value::Object(s.body.clone()), json!({"temperature": 0.7, "top_k": 20, "top_p": 0.9, "seed": 5, "max_tokens": 512, "ignore_eos": true, "min_p": 0.05}));
        assert_eq!((s.effort, s.ctx, s.precision.is_empty() && s.own.is_empty() && s.engine.is_empty()), (Some(self::Effort::Off), None, true));
        assert!(read("  \n # nothing\n").unwrap().names.is_empty() && read("").unwrap().body.is_empty());
        // (the last one holds; -1 takes a seed away)
        assert_eq!(read("--temp 1 --temperature 0.2").unwrap().body["temperature"], 0.2);
        assert!(read("--seed 5 --seed -1 --reasoning-budget -1").unwrap().body.is_empty());
        assert_eq!(read("--presence-penalty -0.5 --reasoning-budget 0").unwrap().body, *json!({"presence_penalty": -0.5, "thinking_token_budget": 0}).as_object().unwrap());
        // (dashes and quotes as a phone or an input method writes them)
        assert_eq!(read("—temp 0.5 ——top-k 3 –-stop “a b”").unwrap().body, *json!({"temperature": 0.5, "top_k": 3, "stop": ["a b"]}).as_object().unwrap());
    }

    #[test]
    fn texts_lists_and_json() {
        let s = read(r#"--stop "END OF" --stop '\n\n' --choice yes --choice "no
maybe" "#).unwrap();
        assert_eq!((s.body["stop"].clone(), s.body["guided_choice"].clone()), (json!(["END OF", "\n\n"]), json!(["yes", "no", "maybe"])));
        assert_eq!(read(r"--regex '\d{3} [a-z]\'").unwrap().body["guided_regex"], r"\d{3} [a-z]\");
        assert_eq!(read(r#"--spec-file "C:\models\a b\x.gguf" --stop "say \"hi\"" --stop it\'s"#).unwrap().body["stop"], json!(["say \"hi\"", "it's"]));
        // a schema with its keys in their order, without quotes, in them, after an =
        let schema = r#"{"type": "object", "properties": {"b": {"type": "string"}, "a": {"enum": ["it's", "}"]}}}"#;
        for line in [format!("--json-schema {schema} --temp 0"), format!("--json-schema={schema}\n--temp 0"), format!("--temp 0 -j '{}'", schema.replace('\'', r"'\''"))] {
            let s = read(&line).unwrap();
            assert_eq!((s.body["json_schema"].as_str(), s.body["temperature"].as_f64()), (Some(schema), Some(0.0)), "{line}");
        }
        assert_eq!(read(r#"--chat-template-kwargs {"a": 1} --logit-bias {"5": -100}"#).unwrap().body, *json!({"chat_template_kwargs": {"a": 1}, "logit_bias": {"5": -100}}).as_object().unwrap());
    }

    #[test]
    fn the_engines_settings() {
        let s = read("--dense int8/bf16 --experts i4 --head file/int8 --vision fp8 --spec mtp:3 --spec-file d.gguf --lossy moe-bf16 --free-rounding --slots 8 --chunk 1024 --decode-chunk 0 --kv ram --ctx 32768 --expert-ram-gb 20 --stream-layers 4 --expert-ram-gb 10.5").unwrap();
        assert_eq!(Value::Object(s.precision), json!({"dense.w": "int8", "dense.a": "bf16", "experts.w": "int4", "head.a": "int8", "vision.w": "fp8"}));
        assert_eq!(Value::Object(s.own), json!({"spec": "mtp:3", "spec_file": "d.gguf", "lossy": ["moe-bf16"], "slots": 8, "chunk": 1024, "decode_chunk": 0, "kv": "ram"}));
        assert_eq!((s.ctx, s.engine), (Some(32768), ["--stream-layers", "4", "--expert-ram-gb", "10.5"].map(str::to_owned).to_vec()));
        assert_eq!(Value::Object(read("--kv fp8").unwrap().precision), json!({"kv.w": "fp8"}));
        for s in ["auto", "off", "mtp", "dflash", "mtp:7", "dflash:1"] {
            assert_eq!(read(&format!("--spec {s}")).unwrap().own["spec"], s);
        }
    }

    #[test]
    fn what_is_wrong_is_said() {
        for (line, says) in [
            ("--tmp 1", "没有 --tmp 这个启动参数，是不是 --temp？"),
            ("--topk 1", "没有 --topk 这个启动参数，是不是 --top-k？"),
            ("--quite-another 1", "没有 --quite-another 这个启动参数"),
            ("-x 1", "没有 -x 这个启动参数"),
            ("temp 1", "「temp」不是启动参数：参数以 -- 开头"),
            ("--temp 0.5 0.6", "「0.6」不是启动参数：参数以 -- 开头"),
            ("--temp", "--temp 后面要写值"),
            ("--temp --top-k 1", "--temp 后面要写值"),
            ("--temp= 1", "--temp 后面要写值"),
            ("--temp hot", "--temp 要写 0 到 5 的数"),
            ("--temperature 9", "--temp 要写 0 到 5 的数"),
            ("--top-k 1.5", "--top-k 要写 -1 到 1000 的整数"),
            ("--spec mtp:8", "--spec 只能写 auto, off, mtp:1 到 mtp:7, dflash:1 到 dflash:15"),
            ("--spec eagle", "--spec 只能写 auto, off, mtp:1 到 mtp:7, dflash:1 到 dflash:15"),
            ("--reasoning-effort strong", "--reasoning-effort 只能写 off, low, medium, high, xhigh"),
            ("--lossy fast", "--lossy 只能写 moe-bf16, gdn-fp16, gemm-split"),
            ("--kv disk", "--kv 只能写 vram, ram, fp8, bf16, int4, nvfp4"),
            ("--stop 'a", "启动参数里有一个引号没有配对"),
        ] {
            assert_eq!(why(line), says, "{line}");
        }
        assert!(why("--dense int3").starts_with("--dense 要写权重格式") && why("--dense int8/x").starts_with("--dense 要写权重格式"));
        for bad in ["--json-schema {\"a\": ", "--json-schema nothing", "--json-schema [1]", "--logit-bias 5"] {
            assert!(why(bad).contains("的 JSON 读不了："), "{bad}");
        }
        // (every name is one option's)
        let mut all: Vec<&str> = OPTIONS.iter().flat_map(|o| o.0.iter().copied()).collect();
        let n = all.len();
        all.sort();
        all.dedup();
        assert_eq!(all.len(), n);
    }

    /// Who asks has a line without what a model is loaded with; it goes before the loader's, one form at most.
    #[test]
    fn the_line_of_who_asks_goes_before_the_loaders() {
        for (line, name) in [("--temp 1 --spec mtp:3", "--spec"), ("--dense int8", "--dense"), ("--free-rounding", "--free-rounding"), ("-c 9000", "--ctx"), ("--slots 2", "--slots"), ("--expert-ram-gb 4", "--expert-ram-gb")] {
            assert_eq!(answer(line).unwrap_err(), format!("{name} 要写在「加载 LLM」的启动参数里：它是加载模型时定下的"), "{line}");
        }
        let of = |own: &str, loader: &str| answer(own).unwrap().over(read(loader).unwrap());
        let loader = "--temp 0.3 --top-k 9 --seed 4 --stop A --json-schema {\"a\": 1} --reasoning-effort off --slots 2 --ctx 9000 --spec off --free-rounding --stream-layers 3";
        let s = of("", loader);
        assert_eq!((s.body["temperature"].as_f64(), s.effort, s.ctx, s.free, s.own["slots"].as_u64(), s.engine.len()), (Some(0.3), Some(Effort::Off), Some(9000), true, Some(2), 2));
        let s = of("--temp 0.9 --seed -1 --stop B --regex x --reasoning-effort high", loader);
        assert_eq!(Value::Object(s.body), json!({"temperature": 0.9, "top_k": 9, "stop": ["B"], "guided_regex": "x"}));
        assert_eq!((s.effort, s.ctx, s.own["spec"].as_str()), (Some(Effort::High), Some(9000), Some("off")));
        assert_eq!(of("--choice a --choice b", "--choice c").body["guided_choice"], json!(["a", "b"]));
    }

    #[test]
    fn a_model_on_the_image_engine_takes_a_part_of_them() {
        let of = |line: &str| read(line).unwrap().on_image_engine(Path::new("/m/one.safetensors"), &json!({"te.a": "int8"}));
        assert_eq!(of("--temp 1 --top-p 1 --top-k 3 --min-p 0.1 --repeat-penalty 1.1 --seed 1 -n 5 --reasoning-effort off"), Ok(json!({"te.a": "int8"})), "what its loader has");
        // (its layers are the text encoder's)
        assert_eq!(of("--dense int8/bf16 --vision file/int8"), Ok(json!({"te.w": "int8", "te.a": "bf16", "vision.a": "int8"})));
        assert_eq!(of("--free-rounding"), Ok(json!({"te.a": "int8", "te.rounding": "free", "vision.rounding": "free"})));
        for (line, name) in [("--temp 1 --typical 0.1", "--typical-p"), ("--spec mtp:3", "--spec"), ("--head int8", "--head"), ("--ctx 9000", "--ctx"), ("--json-schema {}", "--json-schema")] {
            assert_eq!(of(line), Err(format!("{name} 用不上：one.safetensors 是图像引擎跑的模型（Qwen3-VL），没有这个设置")), "{line}");
        }
    }
}
