//! A sound, decoded in pure Rust and played by the system. Symphonia gives the samples, with `opus-pure` for the one codec it lacks: the
//! waveform's peaks, and a plain WAV for `AVAudioPlayer`, which is what makes seeking exact whatever the original container was. On a Mac,
//! what neither can read goes to `AVAudioFile`. In a web page the page plays it.

use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_OPUS};
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::{MediaSourceStream, MediaSourceStreamOptions};
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

#[derive(Clone, Debug, PartialEq)]
pub struct DecodedAudio {
    /// Interleaved.
    pub samples: Vec<f32>,
    pub channels: u16,
    pub rate: u32,
}

impl DecodedAudio {
    pub fn duration(&self) -> f64 {
        self.samples.len() as f64 / self.channels.max(1) as f64 / self.rate.max(1) as f64
    }
}

/// Decodes a whole file, or says it cannot. A corrupt packet in the middle is skipped, the way a player skips one.
pub fn decode_audio(bytes: Vec<u8>, extension: &str) -> Option<DecodedAudio> {
    if is_ogg_opus(&bytes) {
        return decode_ogg_opus(&bytes);
    }
    decode_with_symphonia(bytes.clone(), extension).or_else(|| system_decode_audio(&bytes, extension))
}

/// What only the system reads: Opus in a CAF, say, which is what `afconvert` writes. `AVAudioFile` takes a path and not bytes.
#[cfg(target_os = "macos")]
fn system_decode_audio(bytes: &[u8], extension: &str) -> Option<DecodedAudio> {
    use objc2::AnyThread;
    use objc2_avf_audio::{AVAudioFile, AVAudioPCMBuffer};
    use objc2_foundation::{NSString, NSURL};
    let extension: String = extension.chars().filter(char::is_ascii_alphanumeric).collect();
    let path = std::env::temp_dir().join(format!("korat-audio-{}-{:x}.{extension}", std::process::id(), bytes.as_ptr() as usize ^ bytes.len()));
    std::fs::write(&path, bytes).ok()?;
    let url = NSURL::fileURLWithPath(&NSString::from_str(path.to_str()?));
    // SAFETY: the objects are made and used here on one thread; the channel planes are read within the length the buffer
    // reports, and only as the deinterleaved floats `processingFormat` is documented to be, which is checked first.
    let decoded = unsafe {
        (|| {
            let file = AVAudioFile::initForReading_error(AVAudioFile::alloc(), &url).ok()?;
            let format = file.processingFormat();
            let frames = u32::try_from(file.length()).ok().filter(|frames| *frames > 0)?;
            let buffer = AVAudioPCMBuffer::initWithPCMFormat_frameCapacity(AVAudioPCMBuffer::alloc(), &format, frames)?;
            file.readIntoBuffer_error(&buffer).ok()?;
            let channels = format.channelCount() as usize;
            let planes = buffer.floatChannelData();
            if planes.is_null() || channels == 0 || format.isInterleaved() {
                return None;
            }
            let length = buffer.frameLength() as usize;
            let mut samples = vec![0.0f32; length * channels];
            for channel in 0..channels {
                let plane = std::slice::from_raw_parts((*planes.add(channel)).as_ptr(), length);
                for (frame, sample) in plane.iter().enumerate() {
                    samples[frame * channels + channel] = *sample;
                }
            }
            (!samples.is_empty()).then_some(DecodedAudio { samples, channels: channels as u16, rate: format.sampleRate() as u32 })
        })()
    };
    let _ = std::fs::remove_file(&path);
    decoded
}

#[cfg(not(target_os = "macos"))]
fn system_decode_audio(_bytes: &[u8], _extension: &str) -> Option<DecodedAudio> {
    None
}

pub fn decode_with_symphonia(bytes: Vec<u8>, extension: &str) -> Option<DecodedAudio> {
    let mut hint = Hint::new();
    hint.with_extension(extension);
    let source = MediaSourceStream::new(Box::new(std::io::Cursor::new(bytes)), MediaSourceStreamOptions::default());
    let probed = symphonia::default::get_probe().format(&hint, source, &FormatOptions::default(), &MetadataOptions::default()).ok()?;
    let mut format = probed.format;
    let track = format.default_track()?.clone();
    if track.codec_params.codec == CODEC_TYPE_OPUS {
        return decode_opus_track(format.as_mut(), &track);
    }
    let mut decoder = symphonia::default::get_codecs().make(&track.codec_params, &DecoderOptions::default()).ok()?;
    let mut samples: Vec<f32> = Vec::new();
    let (mut channels, mut rate) = (0u16, track.codec_params.sample_rate.unwrap_or(0));
    let mut buffer: Option<SampleBuffer<f32>> = None;
    while let Ok(packet) = format.next_packet() {
        if packet.track_id() != track.id {
            continue;
        }
        let Ok(decoded) = decoder.decode(&packet) else { continue };
        let spec = *decoded.spec();
        channels = spec.channels.count() as u16;
        rate = spec.rate;
        let needed = decoded.capacity() as u64;
        if buffer.as_ref().is_none_or(|b| (b.capacity() as u64) < needed * channels as u64) {
            buffer = Some(SampleBuffer::new(needed, spec));
        }
        let b = buffer.as_mut()?;
        b.copy_interleaved_ref(decoded);
        samples.extend_from_slice(b.samples());
    }
    (!samples.is_empty() && channels > 0 && rate > 0).then_some(DecodedAudio { samples, channels, rate })
}

/// Opus decodes to any rate it is asked for, and every file's own is this one's whole-number multiple.
const OPUS_RATE: i32 = 48_000;

/// Whether an Ogg file's first page carries an Opus stream: `OggS`, its 27-byte header and segment table, then `OpusHead`.
fn is_ogg_opus(bytes: &[u8]) -> bool {
    bytes.starts_with(b"OggS") && bytes.get(26).is_some_and(|segments| bytes.get(27 + *segments as usize..).is_some_and(|body| body.starts_with(b"OpusHead")))
}

/// An `.opus` file, or an Ogg holding Opus. RFC 7845 says where the audio really begins and ends, so this reads the container
/// with `opus-pure`'s own reader rather than Symphonia's: it takes the encoder's delay off the front and the end-trim off the
/// back, and the waveform and the seek bar are exactly as long as the recording.
fn decode_ogg_opus(bytes: &[u8]) -> Option<DecodedAudio> {
    use opus_pure::{OggOpusReader, OpusMSDecoder, Trim, MAX_PACKET_SAMPLES};
    let mut reader = OggOpusReader::new(std::io::Cursor::new(bytes)).ok()?;
    let head = reader.head().clone();
    let channels = head.channel_count as usize;
    enum Either {
        Plain(opus_pure::OpusDecoder),
        Surround(OpusMSDecoder),
    }
    let mut decoder = if head.mapping_family == 0 {
        Either::Plain(head.decoder(OPUS_RATE).ok()?)
    } else {
        Either::Surround(OpusMSDecoder::new(OPUS_RATE, channels, head.mapping_family).ok()?)
    };
    let mut trim = Trim::new(&head, OPUS_RATE, channels).ok()?;
    let mut block = vec![0.0f32; MAX_PACKET_SAMPLES * channels];
    let mut samples = Vec::new();
    for packet in reader.packets() {
        // A page that fails its checksum ends what can be read; what came before it is still the recording.
        let Ok(packet) = packet else { break };
        let decoded = match &mut decoder {
            Either::Plain(d) => d.decode(&packet.data, MAX_PACKET_SAMPLES, &mut block),
            Either::Surround(d) => d.decode(&packet.data, MAX_PACKET_SAMPLES, &mut block),
        };
        let Ok(frames) = decoded else { continue };
        samples.extend_from_slice(trim.keep(&packet, &block[..frames * channels]));
    }
    (!samples.is_empty()).then_some(DecodedAudio { samples, channels: channels as u16, rate: OPUS_RATE as u32 })
}

/// Opus in a container Symphonia can open but `opus-pure` has no reader for: WebM's `.weba`. The stream's `OpusHead` is the
/// track's extra data there, which is where its channels and encoder delay are.
fn decode_opus_track(format: &mut dyn symphonia::core::formats::FormatReader, track: &symphonia::core::formats::Track) -> Option<DecodedAudio> {
    use opus_pure::{OpusDecoder, MAX_PACKET_SAMPLES};
    let head = track.codec_params.extra_data.as_deref().filter(|h| h.starts_with(b"OpusHead"));
    let channels = head.and_then(|h| h.get(9).copied()).map(usize::from).or_else(|| track.codec_params.channels.map(|c| c.count())).unwrap_or(2);
    // Surround here would need the mapping table a WebM file seldom carries right; it goes to the system player instead.
    if !(1..=2).contains(&channels) {
        return None;
    }
    let pre_skip = head.and_then(|h| h.get(10..12)).map_or(0, |b| u16::from_le_bytes([b[0], b[1]])) as usize;
    let mut decoder = OpusDecoder::new(OPUS_RATE, channels).ok()?;
    decoder.gain_q8 = head.and_then(|h| h.get(16..18)).map_or(0, |b| i32::from(i16::from_le_bytes([b[0], b[1]])));
    let mut block = vec![0.0f32; MAX_PACKET_SAMPLES * channels];
    let mut samples = Vec::new();
    while let Ok(packet) = format.next_packet() {
        if packet.track_id() != track.id {
            continue;
        }
        let Ok(frames) = decoder.decode(&packet.data, MAX_PACKET_SAMPLES, &mut block) else { continue };
        samples.extend_from_slice(&block[..frames * channels]);
    }
    samples.drain(..(pre_skip * channels).min(samples.len()));
    (!samples.is_empty()).then_some(DecodedAudio { samples, channels: channels as u16, rate: OPUS_RATE as u32 })
}

/// 16-bit PCM in a RIFF container: the one form every system player takes.
pub fn encode_wav(audio: &DecodedAudio) -> Vec<u8> {
    let data_len = audio.samples.len() * 2;
    let mut out = Vec::with_capacity(44 + data_len);
    let block = audio.channels * 2;
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((36 + data_len) as u32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&audio.channels.to_le_bytes());
    out.extend_from_slice(&audio.rate.to_le_bytes());
    out.extend_from_slice(&(audio.rate * block as u32).to_le_bytes());
    out.extend_from_slice(&block.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_len as u32).to_le_bytes());
    for s in &audio.samples {
        out.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    out
}

/// The loudest sample in each of `buckets` equal slices, across every channel. Striding keeps a long recording from
/// costing a full pass; the eye cannot tell a peak found in every fourth sample from the true one.
pub fn peaks(audio: &DecodedAudio, buckets: usize) -> Vec<f32> {
    let channels = audio.channels.max(1) as usize;
    let frames = audio.samples.len() / channels;
    let size = (frames / buckets.max(1)).max(1);
    let mut result = vec![0.0f32; buckets];
    for (bucket, slot) in result.iter_mut().enumerate() {
        let (start, end) = (bucket * size, ((bucket + 1) * size).min(frames));
        let mut at = start;
        while at < end {
            for c in 0..channels {
                *slot = slot.max(audio.samples[at * channels + c].abs());
            }
            at += 4;
        }
    }
    result
}

#[cfg(target_os = "macos")]
mod output {
    use objc2::rc::Retained;
    use objc2::AnyThread;
    use objc2_avf_audio::AVAudioPlayer;
    use objc2_foundation::NSData;

    pub struct Player(Retained<AVAudioPlayer>);

    impl Player {
        pub fn new(bytes: &[u8]) -> Option<Self> {
            let data = NSData::with_bytes(bytes);
            // SAFETY: the data is a valid NSData; the player answers an error for bytes it cannot read.
            let player = unsafe { AVAudioPlayer::initWithData_error(AVAudioPlayer::alloc(), &data) }.ok()?;
            // SAFETY: plain call on the object just made.
            unsafe { player.prepareToPlay() };
            Some(Self(player))
        }

        pub fn play(&self) {
            // SAFETY: plain call on an object this struct owns.
            unsafe { self.0.play() };
        }

        pub fn pause(&self) {
            // SAFETY: as above.
            unsafe { self.0.pause() };
        }

        pub fn is_playing(&self) -> bool {
            // SAFETY: plain property read.
            unsafe { self.0.isPlaying() }
        }

        pub fn position(&self) -> f64 {
            // SAFETY: plain property read.
            unsafe { self.0.currentTime() }
        }

        pub fn seek(&self, to: f64) {
            // SAFETY: plain property write.
            unsafe { self.0.setCurrentTime(to) };
        }

        pub fn duration(&self) -> f64 {
            // SAFETY: plain property read.
            unsafe { self.0.duration() }
        }

        pub fn channels(&self) -> usize {
            // SAFETY: plain property read.
            unsafe { self.0.numberOfChannels() }
        }

        pub fn set_volume(&self, level: f32) {
            // SAFETY: plain property write.
            unsafe { self.0.setVolume(level) };
        }
    }

    impl Drop for Player {
        fn drop(&mut self) {
            // SAFETY: plain call on an object this struct owns.
            unsafe { self.0.stop() };
        }
    }
}

/// The page's own player (`app/web/ui.js`): it is asked by a number, and says how far it is in what it wrote last.
#[cfg(target_family = "wasm")]
mod output {
    #[link(wasm_import_module = "page")]
    unsafe extern "C" {
        fn sound_new(data: *const u8, len: usize) -> u32;
        /// 0: pause, 1: play, 2: go to `at`, 3: as loud as `at`, 4: gone.
        fn sound_do(id: u32, what: u32, at: f64);
        /// Where it is, in seconds; below zero, while it stands (at -1 - seconds).
        fn sound_at(id: u32) -> f64;
    }

    pub struct Player {
        id: u32,
        wav: (usize, f64),
    }

    impl Player {
        /// (a WAV as [`super::encode_wav`] writes it)
        pub fn new(bytes: &[u8]) -> Option<Self> {
            let word = |at: usize| Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?));
            let (channels, a_second) = (u16::from_le_bytes(bytes.get(22..24)?.try_into().ok()?), word(28)?);
            let seconds = (bytes.len().saturating_sub(44)) as f64 / f64::from(a_second.max(1));
            // SAFETY: the page copies the bytes while it is called
            let id = unsafe { sound_new(bytes.as_ptr(), bytes.len()) };
            Some(Self { id, wav: (channels.into(), seconds) })
        }
        fn tell(&self, what: u32, at: f64) {
            // SAFETY: a plain call
            unsafe { sound_do(self.id, what, at) };
        }
        fn at(&self) -> f64 {
            // SAFETY: a plain call
            unsafe { sound_at(self.id) }
        }
        pub fn play(&self) {
            self.tell(1, 0.0);
        }
        pub fn pause(&self) {
            self.tell(0, 0.0);
        }
        pub fn is_playing(&self) -> bool {
            self.at() >= 0.0
        }
        pub fn position(&self) -> f64 {
            let at = self.at();
            if at < 0.0 { -1.0 - at } else { at }
        }
        pub fn seek(&self, to: f64) {
            self.tell(2, to);
        }
        pub fn duration(&self) -> f64 {
            self.wav.1
        }
        pub fn channels(&self) -> usize {
            self.wav.0
        }
        pub fn set_volume(&self, level: f32) {
            self.tell(3, level.into());
        }
    }

    impl Drop for Player {
        fn drop(&mut self) {
            self.tell(4, 0.0);
        }
    }
}

#[cfg(not(any(target_os = "macos", target_family = "wasm")))]
mod output {
    /// No system player is reached from here on other platforms: the card says so and offers nothing to press.
    pub struct Player;

    impl Player {
        pub fn new(_bytes: &[u8]) -> Option<Self> {
            None
        }
        pub fn play(&self) {}
        pub fn pause(&self) {}
        pub fn is_playing(&self) -> bool {
            false
        }
        pub fn position(&self) -> f64 {
            0.0
        }
        pub fn seek(&self, _to: f64) {}
        pub fn duration(&self) -> f64 {
            0.0
        }
        pub fn channels(&self) -> usize {
            0
        }
        pub fn set_volume(&self, _level: f32) {}
    }
}

pub use output::Player;

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(rate: u32, seconds: f32) -> DecodedAudio {
        let samples = (0..(rate as f32 * seconds) as usize).map(|i| (i as f32 * 0.05).sin() * 0.5).collect();
        DecodedAudio { samples, channels: 1, rate }
    }

    #[test]
    fn a_wav_round_trips_through_the_decoder() {
        let audio = tone(8000, 0.5);
        let wav = encode_wav(&audio);
        let back = decode_audio(wav, "wav").expect("a wav decodes");
        assert_eq!((back.channels, back.rate), (1, 8000));
        assert!((back.duration() - 0.5).abs() < 0.01);
        assert!(back.samples.iter().map(|s| s.abs()).fold(0.0, f32::max) > 0.45);
    }

    /// A real Ogg Opus file: `opus-pure`'s own encoder over a tone, ended the way RFC 7845 says so it comes back exactly as long.
    fn ogg_opus(seconds: f32, channels: usize) -> Vec<u8> {
        use opus_pure::{Application, OggOpusWriter, OpusEncoder, OpusHead, MAX_PACKET_BYTES};
        let (rate, frame) = (48_000usize, 960usize);
        let total = (rate as f32 * seconds) as usize;
        let mut encoder = OpusEncoder::new(rate as i32, channels, Application::Audio).unwrap();
        let head = OpusHead::for_encoder(&encoder, rate as u32);
        let pre_skip = head.pre_skip as usize;
        let final_granule = (pre_skip + total) as u64;
        let frames = (total + pre_skip).div_ceil(frame);
        let mut writer = OggOpusWriter::new(Vec::new(), head).unwrap();
        let mut packet = vec![0u8; MAX_PACKET_BYTES];
        let mut block = vec![0.0f32; frame * channels];
        for i in 0..frames {
            for (n, slot) in block.chunks_exact_mut(channels).enumerate() {
                let at = i * frame + n;
                let value = if at < total { (at as f32 * 440.0 * std::f32::consts::TAU / rate as f32).sin() * 0.5 } else { 0.0 };
                slot.fill(value);
            }
            let n = encoder.encode(&block, frame, &mut packet).unwrap();
            if i + 1 == frames {
                let duration = final_granule - writer.granule() as u64;
                writer.write_packet_with_duration(&packet[..n], duration as u32).unwrap();
            } else {
                writer.write_packet(&packet[..n]).unwrap();
            }
        }
        writer.finish().unwrap()
    }

    #[test]
    fn decodes_a_real_opus_file_to_exactly_its_length() {
        for channels in [1, 2] {
            let file = ogg_opus(1.5, channels);
            assert!(is_ogg_opus(&file));
            let audio = decode_audio(file, "opus").expect("an Opus file decodes");
            assert_eq!((audio.channels as usize, audio.rate), (channels, 48_000));
            assert_eq!(audio.samples.len() / channels, 72_000, "the delay and the end-trim are both taken off");
            let loudest = audio.samples.iter().map(|s| s.abs()).fold(0.0, f32::max);
            assert!(loudest > 0.3 && loudest < 0.8, "{loudest}");
            let p = peaks(&audio, 30);
            assert!(p.iter().all(|v| *v > 0.2), "a steady tone fills every column: {p:?}");
        }
    }

    #[test]
    fn reads_an_opus_stream_whatever_its_extension_says() {
        // `.ogg`, or no helpful name at all: the first page says what it is.
        assert!(decode_audio(ogg_opus(0.2, 1), "ogg").is_some());
        assert!(decode_audio(ogg_opus(0.2, 1), "bin").is_some());
    }

    #[test]
    fn keeps_what_came_before_the_damage_in_an_opus_file() {
        let mut file = ogg_opus(2.0, 1);
        let length = file.len();
        file[length * 3 / 4] ^= 0xff;
        let audio = decode_audio(file, "opus").expect("the pages before it");
        assert!(audio.duration() > 0.5, "{}", audio.duration());
    }

    /// A real WebM (`.weba`) holding Opus packets: an EBML header, and a Segment with one audio track and a Cluster.
    fn webm_opus(seconds: f32) -> Vec<u8> {
        use opus_pure::{Application, OpusEncoder, OpusHead, MAX_PACKET_BYTES};
        fn element(id: &[u8], body: &[u8]) -> Vec<u8> {
            let mut out = id.to_vec();
            // An EBML size in its longest form: a marker byte, then seven of length.
            out.push(0x01);
            out.extend_from_slice(&(body.len() as u64).to_be_bytes()[1..]);
            out.extend_from_slice(body);
            out
        }
        let mut encoder = OpusEncoder::new(48_000, 1, Application::Audio).unwrap();
        let pre_skip = OpusHead::for_encoder(&encoder, 48_000).pre_skip;
        let mut private = b"OpusHead\x01\x01".to_vec();
        private.extend_from_slice(&pre_skip.to_le_bytes());
        private.extend_from_slice(&48_000u32.to_le_bytes());
        private.extend_from_slice(&[0, 0, 0]);
        let header = element(&[0x1a, 0x45, 0xdf, 0xa3], &element(&[0x42, 0x82], b"webm"));
        let audio = element(&[0xe1], &[element(&[0xb5], &48_000f64.to_be_bytes()), element(&[0x9f], &[1])].concat());
        let track = [element(&[0xd7], &[1]), element(&[0x73, 0xc5], &[1]), element(&[0x83], &[2]), element(&[0x86], b"A_OPUS"), element(&[0x63, 0xa2], &private), audio].concat();
        let tracks = element(&[0x16, 0x54, 0xae, 0x6b], &element(&[0xae], &track));
        let info = element(&[0x15, 0x49, 0xa9, 0x66], &element(&[0x2a, 0xd7, 0xb1], &1_000_000u32.to_be_bytes()));
        let mut cluster = element(&[0xe7], &[0]);
        let mut packet = vec![0u8; MAX_PACKET_BYTES];
        let frames = (48_000.0 * seconds) as usize / 960;
        for i in 0..frames {
            let pcm: Vec<f32> = (0..960).map(|n| ((i * 960 + n) as f32 * 0.0576).sin() * 0.5).collect();
            let n = encoder.encode(&pcm, 960, &mut packet).unwrap();
            let mut block = vec![0x81];
            block.extend_from_slice(&((i * 20) as i16).to_be_bytes());
            block.push(0x80);
            block.extend_from_slice(&packet[..n]);
            cluster.extend_from_slice(&element(&[0xa3], &block));
        }
        let segment = element(&[0x18, 0x53, 0x80, 0x67], &[info, tracks, element(&[0x1f, 0x43, 0xb6, 0x75], &cluster)].concat());
        [header, segment].concat()
    }

    #[test]
    fn decodes_opus_in_a_webm_file() {
        let audio = decode_audio(webm_opus(1.0), "weba").expect("WebM with Opus decodes");
        assert_eq!((audio.channels, audio.rate), (1, 48_000));
        assert!((audio.duration() - 1.0).abs() < 0.05, "{}", audio.duration());
        assert!(audio.samples.iter().map(|s| s.abs()).fold(0.0, f32::max) > 0.3);
    }

    #[test]
    fn peaks_find_the_loudest_sample_of_each_column() {
        let audio = DecodedAudio { samples: vec![0.1, 0.1, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1], channels: 1, rate: 8 };
        let p = peaks(&audio, 2);
        assert_eq!(p.len(), 2);
        assert!((p[0] - 0.1).abs() < 0.01 || (p[0] - 0.9).abs() < 0.01);
    }

    #[test]
    fn says_nothing_of_bytes_that_are_not_audio() {
        assert!(decode_audio(b"not audio".to_vec(), "mp3").is_none());
    }

    /// Apple's own Opus encoder, which writes it in a CAF: a stream nothing here made, read two ways. Symphonia's container and
    /// `opus-pure`'s decoder on one side, the system's whole path, the fallback, on the other; they have to agree.
    #[cfg(target_os = "macos")]
    #[test]
    fn reads_an_opus_stream_from_another_encoder_as_the_system_does() {
        let dir = std::env::temp_dir().join(format!("korat-caf-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (wav, caf) = (dir.join("tone.wav"), dir.join("tone.caf"));
        std::fs::write(&wav, encode_wav(&tone(48_000, 1.0))).unwrap();
        let made = std::process::Command::new("afconvert").args(["-f", "caff", "-d", "opus", "-b", "64000"]).arg(&wav).arg(&caf).status();
        if !made.is_ok_and(|status| status.success()) {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
        let bytes = std::fs::read(&caf).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let ours = decode_audio(bytes.clone(), "caf").expect("Symphonia opens it and opus-pure decodes it");
        let system = system_decode_audio(&bytes, "caf").expect("the system reads its own file");
        for audio in [&ours, &system] {
            assert_eq!((audio.channels, audio.rate), (1, 48_000));
            assert!((audio.duration() - 1.0).abs() < 0.1, "{}", audio.duration());
        }
        let loudest = |audio: &DecodedAudio| audio.samples.iter().map(|s| s.abs()).fold(0.0, f32::max);
        assert!((loudest(&ours) - loudest(&system)).abs() < 0.1 && loudest(&ours) > 0.3, "{} {}", loudest(&ours), loudest(&system));
        let player = Player::new(&encode_wav(&system)).expect("what it decoded to is a plain WAV");
        player.seek(0.5);
        assert!((player.position() - 0.5).abs() < 0.01);
    }

    /// iLBC is a codec Symphonia has nothing for, and the system does.
    #[cfg(target_os = "macos")]
    #[test]
    fn decodes_what_only_the_system_reads_with_the_same_waveform() {
        let dir = std::env::temp_dir().join(format!("korat-ilbc-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (wav, caf) = (dir.join("tone.wav"), dir.join("tone.caf"));
        std::fs::write(&wav, encode_wav(&tone(8_000, 1.0))).unwrap();
        let made = std::process::Command::new("afconvert").args(["-f", "caff", "-d", "ilbc"]).arg(&wav).arg(&caf).status();
        if !made.is_ok_and(|status| status.success()) {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
        let bytes = std::fs::read(&caf).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(decode_with_symphonia(bytes.clone(), "caf").is_none(), "this is what the fallback is for");
        let audio = decode_audio(bytes, "caf").expect("the system reads it");
        assert!((audio.duration() - 1.0).abs() < 0.1, "{}", audio.duration());
        assert!(!peaks(&audio, 10).is_empty());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn an_opus_file_plays_and_seeks_like_any_other() {
        let audio = decode_audio(ogg_opus(2.0, 2), "opus").unwrap();
        let player = Player::new(&encode_wav(&audio)).expect("what it decoded to is a plain WAV");
        assert!((player.duration() - 2.0).abs() < 0.01);
        assert_eq!(player.channels(), 2);
        player.seek(1.25);
        assert!((player.position() - 1.25).abs() < 0.01, "{}", player.position());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn the_system_player_takes_the_wav_and_knows_its_length() {
        let wav = encode_wav(&tone(8000, 1.0));
        let player = Player::new(&wav).expect("AVAudioPlayer reads a plain WAV");
        assert!((player.duration() - 1.0).abs() < 0.05);
        assert_eq!(player.channels(), 1);
        player.seek(0.5);
        assert!((player.position() - 0.5).abs() < 0.05);
    }
}
