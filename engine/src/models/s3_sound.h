// What Chatterbox makes of sounds before its networks see them, on the CPU in fp64: torchaudio's resampler, librosa's trimming of silence, Matcha-TTS's mel rows (24 kHz), kaldi's
// filter bank (the speaker encoder), the voice encoder's mel powers. Numbers a library keeps in fp32 (banks, windows, the resampler's taps) are rounded here too.
#pragma once
#include <cstddef>
#include <vector>

namespace korat {

// torchaudio.transforms.Resample(from, to): a Hann-windowed sinc of 6 zero crossings, cut off at 0.99 of the lower rate -> ceil(to n / from) samples
std::vector<float> sinc_resample(const std::vector<float>& x, int from, int to);
// librosa.effects.trim(top_db): from the first to the last frame (2048 samples every 512, centred) whose power is not more than so far below the loudest one's
std::vector<float> trim_silence(const std::vector<float>& x, double top_db);
// 24 kHz -> [rows][80]: 1920 samples every 480, ends mirrored, ln max(bands of |.|, 1e-5), Slaney's bands up to 8 kHz. Needs more than 720 samples
std::vector<float> matcha_mel(const std::vector<float>& x, int& rows);
// 16 kHz -> planes [80][rows], a band's mean taken off: torchaudio.compliance.kaldi.fbank's defaults (25 ms every 10, no ends, 0.97, Povey's window, 512 points, 20 Hz .. 8 kHz)
std::vector<float> kaldi_bank(const std::vector<float>& x, int& rows);
// 16 kHz -> [rows][40]: 400 samples every 160, centred, ends mirrored, bands of the power, no logarithm
std::vector<float> power_mel40(const std::vector<float>& x, int& rows);

}  // namespace korat
