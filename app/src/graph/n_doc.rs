//! Subtitles, MIDI and files: what is in them and what is made of them.

mod synth;
pub mod words;

use std::path::{Path, PathBuf};

use super::defs::number_text;
use super::local::{Dirs, LocalOut, Nums, cyc, image_out, num_of, parse_color, str_of, texts_at};
use super::n_media;
use super::n_mesh::{files, put};
use super::{Data, Do, Params, Ty};
use crate::mesh::midi;

use words::Line;

const SUBS: &[&str] = &["srt", "vtt", "ass", "lrc"];
const PLACES: &[&str] = &["上", "中间", "下"];

pub fn run(op: Do, nums: &Nums, ins: &[Option<Data>], dirs: &Dirs) -> Result<LocalOut, String> {
    run_op(op, nums, ins, dirs)
}

fn out(outs: Vec<Option<Data>>) -> Result<LocalOut, String> {
    Ok(LocalOut { outs, shown: Vec::new(), texts: Vec::new() })
}

fn read(path: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| format!("读不了 {}：{e}", path.display()))
}

fn subtitles(path: &Path) -> Result<Vec<Line>, String> {
    let v = words::subtitles(&words::decoded(&read(path)?));
    if v.is_empty() { Err(format!("{} 里没有字幕", path.file_name().unwrap_or_default().to_string_lossy())) } else { Ok(v) }
}

fn run_op(op: Do, nums: &Nums, ins: &[Option<Data>], dirs: &Dirs) -> Result<LocalOut, String> {
    // (one file in, one out, item by item)
    let each = |what: &str, ty: Ty, f: &dyn Fn(&Path, &Params) -> Result<(PathBuf, u64), String>| -> Result<LocalOut, String> {
        let v = files(ins, 0, what)?;
        let made = (0..v.len().max(nums.len())).map(|k| f(&cyc(&v, k).0, &nums.params(k))).collect::<Result<Vec<_>, _>>()?;
        out(vec![Some(match ty {
            Ty::Audio => Data::Audio(made),
            t => Data::Files(t, made),
        })])
    };
    match op {
        Do::SubtitleParse => {
            let mut all = Vec::new();
            for (p, _) in files(ins, 0, "字幕")? {
                all.extend(subtitles(&p)?);
            }
            out(vec![Some(Data::Text(all.iter().map(|l| l.text.clone()).collect())), Some(Data::Number(all.iter().map(|l| l.start).collect())), Some(Data::Number(all.iter().map(|l| ((l.end - l.start) * 1000.0).round() / 1000.0).collect()))])
        }
        Do::SubtitleText => {
            let texts = texts_at(ins, 0).filter(|v| !v.is_empty()).ok_or("少文本")?;
            let (mut lines, mut now) = (Vec::new(), 0.0);
            for k in 0..texts.len().max(nums.len()) {
                let p = nums.params(k);
                let t = cyc(&texts, k).trim().to_owned();
                let (start, seconds) = (num_of(&p, "start"), num_of(&p, "seconds"));
                let start = if start < 0.0 { now } else { start };
                let end = start + if seconds > 0.0 { seconds } else { words::reading_time(&t) };
                now = end;
                if !t.is_empty() {
                    lines.push(Line { start, end, text: t });
                }
            }
            let f = str_of(&nums.params(0), "format");
            out(vec![Some(Data::Files(Ty::File, vec![put(words::written(&lines, &f).as_bytes(), &f, dirs)?]))])
        }
        Do::SubtitleShift => each("字幕", Ty::File, &|path, p| {
            let (shift, scale) = (num_of(p, "shift"), num_of(p, "scale"));
            // (what ends before the beginning is gone)
            let moved = subtitles(path)?.into_iter().map(|l| Line { start: (l.start * scale + shift).max(0.0), end: l.end * scale + shift, text: l.text }).filter(|l| l.end > 0.0).collect::<Vec<_>>();
            let own = path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
            let f = match str_of(p, "format") {
                f if SUBS.contains(&f.as_str()) => f,
                _ if own == "ssa" => "ass".into(),
                _ => Some(own).filter(|o| SUBS.contains(&o.as_str())).unwrap_or_else(|| SUBS[0].into()),
            };
            put(words::written(&moved, &f).as_bytes(), &f, dirs)
        }),
        Do::BurnSubtitles => {
            let v = n_media::videos(ins, 0, "视频")?;
            let subs = files(ins, 1, "字幕")?;
            let bin = n_media::need_ffmpeg()?;
            let made = (0..v.len().max(subs.len()).max(nums.len()))
                .map(|k| {
                    let p = nums.params(k);
                    let ink = parse_color(&str_of(&p, "font_color"))?;
                    let look = words::Look { size: num_of(&p, "size"), place: 2 - PLACES.iter().position(|x| *x == str_of(&p, "place")).unwrap_or(2), ink, edge: num_of(&p, "edge"), font: str_of(&p, "font") };
                    burn(&bin, &cyc(&v, k).0, &subtitles(&cyc(&subs, k).0)?, &look, dirs)
                })
                .collect::<Result<Vec<_>, _>>()?;
            out(vec![Some(Data::Video(made))])
        }
        Do::MidiInfo => {
            let v = files(ins, 0, "MIDI")?;
            let (mut pics, mut long, mut bpm, mut count, mut texts) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for k in 0..v.len().max(nums.len()) {
                let (m, p) = (midi::load(&cyc(&v, k).0)?, nums.params(k));
                pics.push(midi::render(&m, num_of(&p, "width") as u32, num_of(&p, "height") as u32));
                long.push(m.length);
                bpm.push(m.tempos.first().map_or(120.0, |t| (t.1 * 100.0).round() / 100.0));
                count.push(m.notes.len() as f64);
                texts.push(about(&m));
            }
            out(vec![image_out(pics), Some(Data::Number(long)), Some(Data::Number(bpm)), Some(Data::Number(count)), Some(Data::Text(texts))])
        }
        Do::MidiTranspose => each("MIDI", Ty::Midi, &|path, p| put(&midi::moved(&read(path)?, num_of(p, "half_tones") as i32, num_of(p, "speed").max(0.01))?, "mid", dirs)),
        Do::MidiSynth => each("MIDI", Ty::Audio, &|path, p| {
            let m = midi::load(path)?;
            if m.notes.is_empty() {
                return Err("MIDI 里没有音符".into());
            }
            n_media::write_pcm(&synth::play(&m, num_of(p, "sample_rate") as u32, num_of(p, "room") as f32), dirs)
        }),
        Do::FileText => {
            let texts = files(ins, 0, "文件")?.iter().map(|(p, _)| words::text_of(p, &read(p)?)).collect::<Result<Vec<_>, _>>()?;
            out(vec![Some(Data::Text(texts))])
        }
        Do::TextFile => {
            let texts = texts_at(ins, 0).filter(|v| !v.is_empty()).ok_or("少文本")?;
            let made = (0..texts.len().max(nums.len())).map(|k| put(cyc(&texts, k).as_bytes(), &str_of(&nums.params(k), "format"), dirs)).collect::<Result<Vec<_>, _>>()?;
            out(vec![Some(Data::Files(Ty::File, made))])
        }
        Do::TableColumn => {
            let v = files(ins, 0, "文件")?;
            let mut cells = Vec::new();
            for k in 0..v.len().max(nums.len()) {
                let (path, p) = (&cyc(&v, k).0, nums.params(k));
                let rows = words::rows(path, &read(path)?)?;
                let head = p.get("header").and_then(serde_json::Value::as_bool).unwrap_or(true);
                let col = words::column(&rows, &str_of(&p, "column"), head)?;
                // (the first row under the head is 0; a negative one counts from the end)
                let rows = &rows[usize::from(head).min(rows.len())..];
                let (start, count) = (num_of(&p, "start") as i64, num_of(&p, "count").max(0.0) as usize);
                let from = if start < 0 { (rows.len() as i64 + start).max(0) } else { start } as usize;
                cells.extend(rows.iter().skip(from).take(if count == 0 { usize::MAX } else { count }).map(|r| r.get(col).cloned().unwrap_or_default()));
            }
            if cells.is_empty() {
                return Err("这几行里什么都没有".into());
            }
            // (numbers only where every cell is one)
            let nums: Option<Vec<f64>> = cells.iter().map(|c| words::number(c)).collect();
            out(vec![Some(Data::Text(cells)), nums.map(Data::Number)])
        }
        _ => Err("这个节点不在本机做".into()),
    }
}

/// What a tune has in it, in the interface's language.
fn about(m: &midi::Midi) -> String {
    let short = |v: f64| number_text((v * 10.0).round() / 10.0);
    let mut lines = vec![format!("{} 秒，{} 个音符，{}/{} 拍", short(m.length), m.notes.len(), m.time.0, m.time.1)];
    if let Some(t) = m.tempos.first() {
        lines.push(format!("{} BPM", short(t.1)));
    }
    if let (Some(a), Some(b)) = (m.notes.iter().map(|n| n.key).min(), m.notes.iter().map(|n| n.key).max()) {
        lines.push(format!("音域 {}–{}", midi::key_name(a), midi::key_name(b)));
    }
    let mut kinds: Vec<&str> = Vec::new();
    for n in &m.notes {
        let k = if n.channel == midi::DRUMS { "鼓" } else { midi::FAMILIES[n.program as usize / 8 % 16] };
        if !kinds.contains(&k) {
            kinds.push(k);
        }
    }
    if !kinds.is_empty() {
        lines.push(kinds.into_iter().map(|k| crate::i18n::tr(k).to_string()).collect::<Vec<_>>().join(" · "));
    }
    lines.iter().map(|l| crate::i18n::tr(l).to_string()).collect::<Vec<_>>().join("\n")
}

/// Draws subtitles into a video: written as an ASS of its own size, which ffmpeg's libass draws.
fn burn(bin: &Path, video: &Path, lines: &[Line], look: &words::Look, dirs: &Dirs) -> Result<(PathBuf, u64), String> {
    let ass = std::env::temp_dir().join(format!("korat-{}-{:016x}.ass", std::process::id(), fastrand::u64(..)));
    std::fs::write(&ass, words::styled(lines, look)).map_err(|e| format!("写不了 {}：{e}", ass.display()))?;
    let r = n_media::transcode(bin, &[video.to_path_buf()], &["-vf".into(), burn_filter(&ass)], &[], "mp4", dirs);
    let _ = std::fs::remove_file(&ass);
    // (many a build of ffmpeg comes without libass)
    r.map_err(|e| if e.contains("No such filter") { "这个 ffmpeg 没有 libass，画不了字幕：换一个完整版的".into() } else { e })
}

/// ffmpeg's filter for a file (its name goes through the filter's own quoting).
fn burn_filter(ass: &Path) -> String {
    let name = ass.to_string_lossy().replace('\\', "/").replace(':', "\\:").replace('\'', "'\\\\\\''");
    format!("subtitles='{name}',pad=ceil(iw/2)*2:ceil(ih/2)*2")
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;

    fn dirs() -> Dirs {
        let d = std::env::temp_dir().join(format!("korat-doc-{}-{}", std::process::id(), fastrand::u64(..)));
        Dirs { outputs: d.join("output"), temp: d.join("temp"), inputs: d.join("input"), origin: None }
    }
    fn run(op: Do, kv: &[(&str, Value)], ins: Vec<Option<Data>>, d: &Dirs) -> Result<LocalOut, String> {
        let mut p: Params = kv.iter().map(|(k, v)| ((*k).to_owned(), v.clone())).collect();
        let def = super::super::def(op);
        for w in &def.widgets {
            p.entry(w.key().to_owned()).or_insert(w.default_value());
        }
        let mut ins = ins;
        ins.resize(def.inputs.len(), None);
        super::super::local::run_local(op, &p, &ins, Default::default(), d)
    }
    fn file(b: &[u8], ext: &str, ty: Ty, d: &Dirs) -> Data {
        Data::Files(ty, vec![put(b, ext, d).unwrap()])
    }
    fn path(d: &Option<Data>) -> PathBuf {
        match d {
            Some(Data::Files(_, v) | Data::Audio(v) | Data::Video(v)) => v[0].0.clone(),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn subtitles_there_and_back() {
        let d = dirs();
        let texts = Data::Text(vec!["你好".into(), "two\nlines".into()]);
        for f in SUBS {
            let made = run(Do::SubtitleText, &[("format", json!(f)), ("seconds", json!(1.5))], vec![Some(texts.clone())], &d).unwrap();
            let moved = run(Do::SubtitleShift, &[("shift", json!(2.0)), ("scale", json!(2.0)), ("format", json!(f))], vec![made.outs[0].clone()], &d).unwrap();
            let o = run(Do::SubtitleParse, &[], vec![moved.outs[0].clone()], &d).unwrap();
            let Some(Data::Text(t)) = &o.outs[0] else { panic!() };
            // (LRC has one line a time, and no ends)
            assert_eq!(t[0], "你好", "{f}");
            assert_eq!(t[1].replace('\n', " "), "two lines", "{f}");
            assert!(matches!(&o.outs[1], Some(Data::Number(v)) if *v == [2.0, 5.0]), "{f} {:?}", o.outs[1]);
            assert!(*f == "lrc" || matches!(&o.outs[2], Some(Data::Number(v)) if *v == [3.0, 3.0]), "{f} {:?}", o.outs[2]);
        }
        // (made of others in their own format, unless another is asked for)
        let ssa = file(words::written(&[Line { start: 1.0, end: 2.0, text: "a".into() }], "ass").as_bytes(), "ssa", Ty::File, &d);
        let kept = run(Do::SubtitleShift, &[], vec![Some(ssa.clone())], &d).unwrap();
        assert_eq!(path(&kept.outs[0]).extension().unwrap(), "ass");
        assert_eq!(path(&run(Do::SubtitleShift, &[("format", json!("vtt"))], vec![Some(ssa)], &d).unwrap().outs[0]).extension().unwrap(), "vtt");
        assert!(run(Do::SubtitleParse, &[], vec![Some(file(b"nothing", "srt", Ty::File, &d))], &d).is_err());
        assert_eq!(burn_filter(Path::new("/t/a b.ass")), "subtitles='/t/a b.ass',pad=ceil(iw/2)*2:ceil(ih/2)*2");
        assert!(burn_filter(Path::new("C:\\t\\a.ass")).starts_with("subtitles='C\\:/t/a.ass'"));
    }

    #[test]
    fn subtitles_into_a_video() {
        let d = dirs();
        let Ok(bin) = n_media::need_ffmpeg() else { return };
        std::fs::create_dir_all(&d.temp).unwrap();
        let film = n_media::film(&bin, (320, 180), 10.0, 20, &d, &|_| image::RgbaImage::from_pixel(320, 180, image::Rgba([0, 0, 0, 255]))).unwrap();
        let subs = file("1\n00:00:01,000 --> 00:00:02,000\nHELLO\n".as_bytes(), "srt", Ty::File, &d);
        let o = run(Do::BurnSubtitles, &[("size", json!(15.0)), ("place", json!("上"))], vec![Some(Data::Video(vec![film])), Some(subs)], &d).unwrap();
        let frames = super::super::local::run_local(Do::VideoSplit, &Params::new(), &[o.outs[0].clone()], Default::default(), &d).unwrap();
        let Some(Data::Image(v)) = &frames.outs[0] else { panic!() };
        let lit = |k: usize, top: bool| v[k].to_rgba().enumerate_pixels().filter(|(_, y, p)| (*y < 90) == top && p[0] > 200).count();
        assert_eq!((v.len(), lit(3, true), lit(15, false)), (20, 0, 0));
        assert!(lit(15, true) > 100, "{}", lit(15, true));
    }

    #[test]
    fn tunes() {
        let d = dirs();
        let m = midi::Midi { time: (4, 4), tempos: vec![(0.0, 120.0)], notes: vec![midi::Note { start: 0.0, end: 1.0, key: 69, hard: 0.9, channel: 0, program: 73, track: 0, pan: 0.0 }], ..Default::default() };
        let tune = file(&midi::write(&m), "mid", Ty::Midi, &d);
        let up = run(Do::MidiTranspose, &[("half_tones", json!(12)), ("speed", json!(0.5))], vec![Some(tune.clone())], &d).unwrap();
        let i = run(Do::MidiInfo, &[], vec![up.outs[0].clone()], &d).unwrap();
        assert!(matches!(&i.outs[1], Some(Data::Number(v)) if (v[0] - 2.0).abs() < 0.01) && matches!(&i.outs[4], Some(Data::Text(t)) if t[0].contains("A5")) && matches!(&i.outs[0], Some(Data::Image(v)) if v.len() == 1));
        let s = run(Do::MidiSynth, &[("room", json!(0.0))], vec![Some(tune)], &d).unwrap();
        let p = n_media::read(&path(&s.outs[0])).unwrap();
        assert!(p.rate == 44100 && p.ch.len() == 2 && p.len() > 44100);
        // (its pitch: as often as it goes up through 0 in the middle of the note)
        let c = &p.ch[0][11025..33075];
        let ups = c.windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0).count() as f32 * 2.0;
        assert!((ups - 440.0).abs() < 12.0, "{ups}");
        assert!(n_media::loudest(&p) > 0.2 && n_media::loudest(&p) < 0.9);
        assert!(run(Do::MidiInfo, &[], vec![Some(file(b"x", "mid", Ty::Midi, &d))], &d).is_err());
    }

    #[test]
    fn every_family_and_drum_sounds() {
        let note = |start: f64, key: u8, channel: u8, program: u8| midi::Note { start, end: start + 0.3, key, hard: 0.8, channel, program, track: 0, pan: 0.0 };
        for k in 0..16 {
            let p = synth::play(&midi::Midi { notes: vec![note(0.0, 60, 0, k * 8)], length: 0.3, ..Default::default() }, 22050, 0.2);
            assert!(p.ch.iter().flatten().all(|v| v.is_finite()) && n_media::loudest(&p) > 0.05, "{}", midi::FAMILIES[k as usize]);
            // (it ends)
            let tail = p.ch[0].iter().rev().take(200).fold(0f32, |m, v| m.max(v.abs()));
            assert!(tail < 0.02, "{} {tail}", midi::FAMILIES[k as usize]);
        }
        // (a room dies away too)
        let p = synth::play(&midi::Midi { notes: vec![note(0.0, 60, 0, 0)], length: 20.0, ..Default::default() }, 22050, 1.0);
        let level = |a: usize| p.ch[1][a..a + 2205].iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(level(11025) > 0.005 && level(22050 * 19) < 1e-4, "{} {}", level(11025), level(22050 * 19));
        let p = synth::play(&midi::Midi { notes: (35..82).map(|k| note(f64::from(k - 35) * 0.1, k, 9, 0)).collect(), length: 5.0, ..Default::default() }, 22050, 0.0);
        assert!(p.ch[0].chunks(2205).take(47).all(|c| c.iter().any(|v| v.abs() > 0.005)));
    }

    #[test]
    fn files_and_tables() {
        let d = dirs();
        let csv = "名字,分数\n\"猫, 大的\",3.5\n狗,\"1,200\"\n";
        let table = file(csv.as_bytes(), "csv", Ty::File, &d);
        let o = run(Do::TableColumn, &[("column", json!("分数"))], vec![Some(table.clone())], &d).unwrap();
        assert!(matches!(&o.outs[1], Some(Data::Number(v)) if *v == [3.5, 1200.0]));
        let o = run(Do::TableColumn, &[("column", json!("1")), ("header", json!(false)), ("start", json!(1)), ("count", json!(1))], vec![Some(table.clone())], &d).unwrap();
        assert!(matches!(&o.outs[0], Some(Data::Text(v)) if v == &["猫, 大的"]) && o.outs[1].is_none());
        assert!(run(Do::TableColumn, &[("column", json!("没有"))], vec![Some(table.clone())], &d).is_err_and(|e| e.contains("没有")));
        let last = run(Do::TableColumn, &[("start", json!(-1))], vec![Some(table)], &d).unwrap();
        assert!(matches!(&last.outs[0], Some(Data::Text(v)) if v == &["狗"]), "the last row of the first column");
        let f = run(Do::TextFile, &[("format", json!("html"))], vec![Some(Data::Text(vec!["<p>a &amp; b</p><script>x</script><p>c</p>".into()]))], &d).unwrap();
        assert_eq!(path(&f.outs[0]).extension().unwrap(), "html");
        let t = run(Do::FileText, &[], vec![f.outs[0].clone()], &d).unwrap();
        assert!(matches!(&t.outs[0], Some(Data::Text(v)) if v == &["a & b\nc"]), "{:?}", t.outs[0]);
        let docx = crate::mesh::zip::write(&[("word/document.xml", "<w:document><w:body><w:p><w:r><w:t>一</w:t></w:r><w:r><w:t xml:space=\"preserve\"> 二</w:t></w:r></w:p><w:p><w:r><w:t>三</w:t></w:r></w:p></w:body></w:document>".as_bytes())]);
        let t = run(Do::FileText, &[], vec![Some(file(&docx, "docx", Ty::File, &d))], &d).unwrap();
        assert!(matches!(&t.outs[0], Some(Data::Text(v)) if v == &["一 二\n三"]), "{:?}", t.outs[0]);
        let xlsx = crate::mesh::zip::write(&[
            ("xl/sharedStrings.xml", "<sst><si><t>猫</t></si><si><r><t>大</t></r><r><t>狗</t></r></si></sst>".as_bytes()),
            (
                "xl/worksheets/sheet1.xml",
                b"<worksheet><sheetData><row r=\"1\"><c r=\"A1\" t=\"s\"><v>0</v></c><c r=\"C1\"><v>7</v></c></row><row r=\"2\"><c r=\"A2\" t=\"s\"><v>1</v></c><c r=\"B2\" t=\"inlineStr\"><is><t>x</t></is></c></row></sheetData></worksheet>",
            ),
        ]);
        let t = run(Do::FileText, &[], vec![Some(file(&xlsx, "xlsx", Ty::File, &d))], &d).unwrap();
        assert!(matches!(&t.outs[0], Some(Data::Text(v)) if v == &["猫,,7\n大狗,x"]), "{:?}", t.outs[0]);
        assert!(run(Do::FileText, &[], vec![Some(file(b"%PDF-1.7", "pdf", Ty::File, &d))], &d).is_err());
    }
}
