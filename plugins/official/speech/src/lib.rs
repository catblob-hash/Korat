//! What the speech plugins share. The service imports these modules too.
//! Around a model stand: a text as its lines, who says each, pauses (`script`), numbers and signs written out (`spoken`), long texts in pieces, and what was said as one sound with its times (`join`).

#![allow(dead_code)]

pub mod pcm;
pub mod script;
#[path = "speech_join.rs"]
pub mod join;
#[path = "speech_text.rs"]
pub mod words;
pub mod spoken;
/// (what `words` asks a tokenizer for)
pub mod prompt {
    pub struct Prompter(pub korat_tokens::Tokenizer);
    impl Prompter {
        pub fn encode(&self, text: &str) -> anyhow::Result<Vec<u32>> { Ok(self.0.encode(text)) }
    }
}

use join::{Join, srt};
use korat_plugin::{Audio, Call, Error, Result, Value, bail};
use script::Part;

/// A recording longer than this is a mistake: the models want 3 to 10 seconds of a voice.
pub const LONGEST_VOICE: usize = 60;

/// A sound as one channel at another rate, as torchaudio has it.
pub fn mono(a: &Audio, rate: u32, most: usize) -> Result<Vec<f32>> {
    let c = a.channels.max(1);
    let x: Vec<f32> = if c == 1 { a.samples.clone() } else { a.samples.chunks_exact(c).map(|f| f.iter().sum::<f32>() / c as f32).collect() };
    if x.is_empty() { bail!("an empty recording"); }
    if x.len() > most * a.rate as usize { bail!("a recording of a voice longer than {most} seconds: 3 to 10 are best"); }
    Ok(pcm::resample(&x, a.rate, rate))
}

/// A line of one voice, as the model is to say it.
#[derive(Clone, Debug)]
pub struct Line { pub text: String, pub who: usize, /** told in the text itself, behind a name */ pub how: String, pub seed: u64 }
/// The lines that make one sound, and the silences around them, in seconds.
#[derive(Clone, Debug, Default)]
pub struct Sound { pub from: usize, pub gaps: Vec<f64>, pub tail: f64 }

/// How texts become sounds: the options all speech nodes have (`pause`, `piece`, `speed`, `normalize`, `sample_rate`, `seed`).
#[derive(Clone, Debug)]
pub struct How { pub pause: f64, pub piece: Option<f64>, pub speed: f64, pub normalize: bool, pub rate: Option<u32>, pub seed: u64 }
impl How {
    pub fn of(call: &Call) -> Result<How> {
        let h = How {
            pause: call.number("pause").unwrap_or(0.25), piece: call.number("piece").ok(), speed: call.number("speed").unwrap_or(1.0), normalize: call.on("normalize"),
            rate: call.number("sample_rate").ok().filter(|r| *r > 0.0).map(|r| r as u32), seed: call.number("seed").unwrap_or(0.0).max(0.0) as u64,
        };
        if !(0.1..=10.0).contains(&h.speed) { bail!("the speed lies between 0.1 and 10"); }
        if h.rate.is_some_and(|r| !(8_000..=192_000).contains(&r)) { bail!("the sample rate lies between 8000 and 192000"); }
        if h.piece.is_some_and(|p| p != 0.0 && !(3.0..=600.0).contains(&p)) { bail!("a piece lies between 3 and 600 seconds (0: a text is never cut)"); }
        Ok(h)
    }
}

/// Texts as lines. names: of the voices ("": called by its number), none of which has to be meant; `voices` of them go round over the texts; cuts: (a text longer than so many seconds is said in
/// pieces, of so many).
pub fn lines(texts: &[String], voices: usize, names: &[String], language: &str, h: &How, cuts: Option<(f64, f64)>) -> Result<(Vec<Line>, Vec<Sound>)> {
    let (mut out, mut sounds) = (Vec::new(), Vec::new());
    for (k, text) in texts.iter().enumerate() {
        let mut s = Sound { from: out.len(), ..Sound::default() };
        let mut rest: Option<f64> = None;
        let parts = script::parts(text, names);
        // (the blanks around a mark or a name are nobody's)
        let cut = parts.len() > 1;
        for p in parts {
            let (who, how, text) = match p {
                Part::Rest(t) => { rest = Some(rest.unwrap_or(0.0) + t); continue; }
                Part::Say { who, how, text } => (who.unwrap_or(k % voices.max(1)), how, if cut { text.trim().to_owned() } else { text }),
            };
            let text = if h.normalize { spoken::written_out(&text, language) } else { text };
            for t in pieces(&text, cuts, h.piece) {
                s.gaps.push(rest.take().unwrap_or(if s.gaps.is_empty() { 0.0 } else { h.pause }));
                let j = (s.gaps.len() - 1) as u64;
                out.push(Line { text: t, who, how: how.clone(), seed: h.seed.wrapping_add(k as u64).wrapping_add(j << 20) });
            }
        }
        if s.gaps.is_empty() { bail!("no text to say"); }
        s.tail = rest.unwrap_or(0.0);
        sounds.push(s);
    }
    if sounds.is_empty() { bail!("no text to say"); }
    Ok((out, sounds))
}

/// A long text cut at the ends of its sentences, into as many pieces as are needed, all of about one length.
fn pieces(text: &str, cuts: Option<(f64, f64)>, asked: Option<f64>) -> Vec<String> {
    let whole = || vec![text.to_owned()];
    let Some((most, each)) = cuts else { return whole() };
    let (most, each) = match asked { None => (most, each), Some(s) if s > 0.0 => (s, s), Some(_) => return whole() };
    let seconds = words::frames_for(text, None, 1.0) as f64 / 25.0;
    if seconds <= most { return whole(); }
    let n = (seconds / each).ceil();
    let l = words::pieces(text, (text.chars().count() as f64 / n * 1.1).ceil() as usize, 3);
    if l.is_empty() { whole() } else { l }
}

/// What was said, line by line at the model's rate, as the node's sounds and their subtitles.
pub fn give(call: &mut Call, lines: &[Line], sounds: &[Sound], said: &[Vec<f32>], rate: u32, h: &How) -> Result {
    let (mut audio, mut subtitles) = (Vec::new(), Vec::new());
    for s in sounds {
        let mut j = Join::new(rate, h.rate, h.speed, s.gaps.clone(), s.tail);
        let own = s.from..s.from + s.gaps.len();
        for (i, x) in said[own.clone()].iter().enumerate() { j.push(x, i, true); }
        if j.out.is_empty() || !j.whole() { bail!("the model said nothing: try another seed"); }
        let times: Vec<(f64, f64, String)> = lines[own].iter().zip(&j.times).map(|(l, t)| (t.0, t.1, l.text.clone())).collect();
        subtitles.push(Value::Text(srt(&times)));
        audio.push(Value::Audio(Audio { rate: j.rate(), channels: 1, samples: std::mem::take(&mut j.out) }));
    }
    audio.into_iter().for_each(|a: Value| call.give("audio", a));
    subtitles.into_iter().for_each(|s: Value| call.give("subtitles", s));
    Ok(())
}

pub fn wrong(e: anyhow::Error) -> Error { Error::new(format!("{e:#}")) }
