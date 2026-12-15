# Official Vidu S3 avatar audio conditioning (engine/apps/media.py _build_avatar_audio) for engine comparison.
#   audio_ref.py <audio_vae> <wav2vec2> <out> duration [seed] [jitter=rel] [w2v=cpu|cuda]   (VIDU_CODE: the code)
# writes wave.f32 ([2][L] synthetic speech-like stereo, L = duration * 48000 + 3000 so trimming is exercised) and
# ref_audio.f32 ([T][832] fp32). jitter perturbs the waveform by rel * |x| for the official-vs-official floor.
import sys, os, math
import numpy as np, torch
sys.path.insert(0, os.environ.get("VIDU_CODE", os.path.expanduser("~/korat-ref/vidu/code")))
import types
if "imageio_ffmpeg" not in sys.modules:  # media.py imports the mp4 writer; not used here
    try:
        import imageio_ffmpeg  # noqa: F401
    except ImportError:
        sys.modules["imageio_ffmpeg"] = types.SimpleNamespace(get_ffmpeg_exe=lambda: "ffmpeg")
from engine.apps.media import _build_avatar_audio
from engine.audio_vae import DacAudioVAE
from engine.wav2vec import Wav2Vec2Encoder
vae_p, w2v_p, out, dur = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
seed = int(sys.argv[5]) if len(sys.argv) > 5 and "=" not in sys.argv[5] else 0
opt = dict(a.split("=", 1) for a in sys.argv[5:] if "=" in a)
os.makedirs(out, exist_ok=True)
wp = os.path.join(out, "wave.f32")
if os.path.exists(wp) and "jitter" in opt:
    w = np.fromfile(wp, np.float32).reshape(2, -1)
else:
    g = np.random.default_rng(seed)
    L = int(dur * 48000) + 3000
    t = np.arange(L) / 48000.0
    env = 0.5 + 0.5 * np.sin(2 * math.pi * 3.1 * t) ** 2
    f0 = 140 + 30 * np.sin(2 * math.pi * 0.7 * t)
    ph = 2 * math.pi * np.cumsum(f0) / 48000.0
    voice = sum(np.sin(k * ph) / k for k in range(1, 12)) * env * 0.25
    w = np.stack([voice + 0.02 * g.standard_normal(L), 0.8 * voice + 0.02 * g.standard_normal(L)]).astype(np.float32)
    w[:, : L // 7] *= 1.3  # a little clipping
    w.tofile(wp)
if "jitter" in opt:
    r = float(opt["jitter"])
    g = np.random.default_rng(seed + 1)
    w = (w * (1 + r * g.uniform(-1, 1, w.shape))).astype(np.float32)
dev = opt.get("w2v", "cpu")
vae = DacAudioVAE.from_config({"path": vae_p, "device": "cpu", "dtype": "fp32"})
w2v = Wav2Vec2Encoder(w2v_p, device=dev, dtype="bf16")
a = _build_avatar_audio(torch.from_numpy(w)[None], dur, vae, w2v, "cpu")
a = a[0].float().transpose(0, 1).contiguous().numpy()
a.tofile(os.path.join(out, opt.get("name", "ref_audio.f32" if "jitter" not in opt else "jit_audio.f32")))
print("ref", a.shape, float(np.abs(a[:, :64]).mean()), float(np.abs(a[:, 64:]).mean()))
