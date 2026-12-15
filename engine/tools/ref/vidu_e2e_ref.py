#!/usr/bin/env python3
"""Official Vidu S3 end to end on one GPU, for the engine's "vidu" job: validate_transformers.py's prepare_inputs /
encode_pixels / generate_low_res / refine_decode / save_result flow in one process (the modules and patches of
vidu_ref.py: exact attention, single-GPU models), with the captions' T5Gemma states read from a file so both sides
start from the same text conditioning.

  vidu_e2e_ref.py avatar <backbone> <refiner> <Vidu-S3 root> <Wan2.2_VAE.pth> <wav2vec dir> <out dir>
        image=<png> audio=<PCM16 wav> duration=<s> caption=<f32 [L][3584]> [seed=42] [resolution=512] [jitter=rel]
        [feat=<f32 [T][832]>] [source=<f32 [F][h*w][48]>] [stage=backbone|refine]
  vidu_e2e_ref.py editing <backbone> <refiner> <Vidu-S3 root> <Wan2.2_VAE.pth> - <out dir>
        video=<file> caption=<f32> [refs=a.png,b.png] [duration=s] [seed=42] [resolution=512] [jitter=rel]
        [source=<f32 [F][h*w][48]>] [stage=backbone|refine] [state=<state.pt>] [refseed=n]

writes frames.u8 [F][2H][2W][3] (the decoded frames as save_result keeps them), audio.f32 (Avatar: the mux audio
[2][F * 2000]), dumps of the stages (px.f32 / hr_px.f32 [F][H][W][3], audio_feat.f32 [T][832], source.f32, low_<i>.f32,
refined_<i>.f32) and info.json.
jitter moves the caption states by ~rel (bf16-rounded) for an official-vs-official floor; feat replaces the audio
features (the engine's, to compare the backbone alone); stage=backbone stops after the backbone (state.pt) and
stage=refine runs the refiner and decoder from it in a new process (the two do not fit 14 GB of host memory together).
"""
import gc
import json
import os
import subprocess
import sys
import types
import wave
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29512")
os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("LOCAL_RANK", "0")
if "imageio_ffmpeg" not in sys.modules:  # media.py imports the mp4 writer's ffmpeg; the system one decodes here
    try:
        import imageio_ffmpeg  # noqa: F401
    except ImportError:
        sys.modules["imageio_ffmpeg"] = types.SimpleNamespace(get_ffmpeg_exe=lambda: "ffmpeg")

import vidu_ref as VR  # noqa: E402  (official code on sys.path, attention / kernel patches applied)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from engine.apps import media as M  # noqa: E402
from engine.audio_vae import DacAudioVAE  # noqa: E402
from engine.wav2vec import Wav2Vec2Encoder  # noqa: E402
from engine.transformer.base import (ViduS3AvatarBackboneRequest, ViduS3AvatarRefinerRequest,  # noqa: E402
                                     ViduS3EditingBackboneRequest, ViduS3EditingRefinerRequest)
from engine.video_vae.wvae.wvae_processor import WVAEProcessor  # noqa: E402


def save(path, t):
    t.detach().float().cpu().contiguous().numpy().tofile(path)


def load_wav(path):
    """media.load_audio for a PCM16 WAV (soundfile's float32: x / 32768) at 48 kHz: [1, C, T], mono doubled."""
    with wave.open(str(path)) as w:
        assert w.getsampwidth() == 2, "PCM16 WAV expected"
        ch, sr = w.getnchannels(), w.getframerate()
        data = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, ch).astype(np.float32) / 32768.0
    audio = torch.from_numpy(data).transpose(0, 1).unsqueeze(0)
    if audio.shape[1] == 1:
        audio = audio.repeat(1, 2, 1)
    return M.resample_audio(audio, sr, 48000)


def load_editing_video(video, resolution, frame_limit):
    """validate_transformers.load_editing_video with the system ffmpeg."""
    first_png = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(video), "-an", "-frames:v", "1",
                                         "-f", "image2pipe", "-c:v", "png", "pipe:1"])
    from io import BytesIO
    from PIL import Image
    with Image.open(BytesIO(first_png)) as image:
        sw, sh = image.size
    height, width = M.editing_resolution(resolution, sw, sh)
    cmd = ["ffmpeg", "-v", "error", "-xerror", "-i", str(video), "-an", "-vf", "fps=24:round=up"]
    if frame_limit is not None:
        cmd += ["-frames:v", str(frame_limit)]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    fb = sh * sw * 3
    batches = []
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as dec:
        while data := dec.stdout.read(8 * fb):
            assert len(data) % fb == 0
            fr = torch.frombuffer(bytearray(data), dtype=torch.uint8).reshape(-1, sh, sw, 3).permute(0, 3, 1, 2).float()
            fr = torch.nn.functional.interpolate(fr, size=(height, width), mode="bilinear", align_corners=False, antialias=True)
            batches.append(fr.div_(127.5).sub_(1))
    return torch.cat(batches).permute(1, 0, 2, 3).unsqueeze(0)


def main():
    pos, kw = VR.args_of(sys.argv[1:])
    task, backbone, refiner, root, vae_path, w2v_path, out = pos[:7]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if kw.get("stage") == "refine":  # from a stage=backbone run's state.pt (a fresh process: less host memory)
        st = torch.load(Path(kw.get("state", out / "state.pt")), weights_only=False)
        if "refseed" in kw:  # refseed=<n>: another seed for the refiner's noise only (the size of a noise change)
            st["refseed"] = int(kw["refseed"])
        return refine_decode(st, refiner, root, vae_path, out)
    avatar = task == "avatar"
    seed, preset = int(kw.get("seed", 42)), kw.get("resolution", "512")
    dev = torch.device("cuda")
    cap = torch.from_numpy(np.fromfile(kw["caption"], np.float32)).reshape(-1, 3584)
    if "jitter" in kw:
        jg = torch.Generator().manual_seed(99)
        cap = cap + float(kw["jitter"]) * cap.abs() * torch.randn(cap.shape, generator=jg)
    hidden = cap.to(torch.bfloat16)[None]
    mask = torch.ones(1, hidden.shape[1], dtype=torch.long)
    info = {"task": task, "seed": seed, "resolution": preset}
    # ---- prepare_inputs ----
    if avatar:
        duration = float(kw["duration"])
        from PIL import Image
        with Image.open(kw["image"]) as im:
            height, width = M.resolve_resolution(preset, im)
        pixels = M.load_image(kw["image"], height, width)
        hr_image = M.load_image(kw["image"], 2 * height, 2 * width)
        audio = load_wav(kw["audio"])
        samples = round(48000 * duration)
        assert audio.shape[-1] >= samples, "the audio must cover the duration"
        audio = audio[..., :samples]
        dac = DacAudioVAE.from_config({"path": str(Path(root) / "audio_vae"), "device": "cpu", "dtype": "fp32"})
        speech = Wav2Vec2Encoder(w2v_path, device="cpu", dtype="bf16")
        feats = M._build_avatar_audio(audio, duration, dac, speech, torch.device("cpu"))
        dac.release()
        speech.release()
        if "feat" in kw:  # feat=<f32 [T][832]>: these audio features instead (e.g. the engine's, to test the rest alone)
            given = torch.from_numpy(np.fromfile(kw["feat"], np.float32)).reshape(-1, 832).T[None]
            assert given.shape == feats.shape, (given.shape, feats.shape)
            feats = given
        save(out / "audio_feat.f32", feats[0].transpose(0, 1))
        audio_ref, speech_cond = feats[:, :64], feats[:, 64:]
        expected = inference = M.frames_for_duration(duration)
    else:
        limit = max(1, round(float(kw["duration"]) * 24)) if "duration" in kw else None
        pixels = load_editing_video(kw["video"], preset, limit)
        _, _, nf, height, width = pixels.shape
        duration = nf / 24
        expected = nf
        inference = max(9, expected)
        inference += (1 - inference) % 4
        if inference > expected:
            pixels = torch.cat((pixels, pixels[:, :, -1:].expand(-1, -1, inference - expected, -1, -1)), dim=2)
        ref_paths = [p for p in kw.get("refs", "").split(",") if p]
        ref_pixels = [M.load_editing_reference(Path(p), preset) for p in ref_paths]
    save(out / "px.f32", pixels[0].permute(1, 2, 3, 0))  # [F][H][W][3]
    if avatar:
        save(out / "hr_px.f32", hr_image[0].permute(1, 2, 3, 0))
    info.update(height=height, width=width, expected_frames=expected, inference_frames=inference, duration=duration)
    print(json.dumps(info), flush=True)
    # ---- encode_pixels ----
    vae = WVAEProcessor(vae_path, encoder_only=True, parallel=True, dtype="bf16")
    vae.initialize()
    if avatar:
        source = vae.encode_single_image(pixels.to(dev)).transpose(1, 2).cpu()
        hr_reference = vae.encode_single_image(hr_image.to(dev)).transpose(1, 2).cpu()
        save(out / "hr_ref.f32", hr_reference[0].flatten(2).permute(1, 2, 0))
    else:
        source = vae.encode_only(pixels).transpose(1, 2).cpu()
        refs = tuple(vae.encode_single_image(p.to(dev)).transpose(1, 2).cpu() for p in ref_pixels)
    if "source" in kw:  # source=<f32 [F][h*w][48]>: this source latent instead (the engine's, to test the rest alone)
        given = torch.from_numpy(np.fromfile(kw["source"], np.float32)).reshape(source.shape[2], -1, source.shape[1])
        source = given.permute(2, 0, 1).reshape(source.shape).to(source.dtype)
    save(out / "source.f32", source[0].flatten(2).permute(1, 2, 0))  # [F][h*w][48]
    vae.release()
    del vae, pixels
    gc.collect()
    torch.cuda.empty_cache()
    # ---- generate_low_res ----
    cfgp = Path(backbone) / "config.json" if Path(backbone).is_dir() else Path(backbone).with_name("config.json")
    pro = "num_experts" in json.loads(cfgp.read_text())
    if pro:
        VR.MB.load_weights = VR.make_loader(offload_caption=False)
        model = VR.MB.ViduS3MoEBackbone(path=backbone, task=task, gemm_backend="w4a8", device="cuda")
    else:
        VR.DB.load_weights = VR.make_loader(offload_caption=avatar)
        if avatar:
            VR.DB.ViduS3DenseBackbone.to = VR.to_except_caption
            VR.DM.DenseBlock.prepare_conditions = VR.caption_streamed(VR.DM.DenseBlock.prepare_conditions)
        model = VR.DB.ViduS3DenseBackbone(path=backbone, task=task, gemm_backend="int8", device="cuda")
        if not avatar:
            # history K/V in host memory, each block's brought back for its call; and the full-cache chunks through
            # the eager loop the CUDA-graph replay stands for (its staging of every layer does not fit 16 GB)
            orig_edit = VR.DM.DenseAttention.forward_editing

            def fwd_edit(self, target, source, conditions, history, pos, *, cache_sink, stage=None):
                history = [VR.DM.KV(h.key.to("cuda", non_blocking=True), h.value.to("cuda", non_blocking=True))
                           for h in history]
                return orig_edit(self, target, source, conditions, history, pos, cache_sink=cache_sink, stage=stage)

            VR.DM.DenseAttention.forward_editing = fwd_edit
            VR.DB.ViduS3DenseBackbone.replay_editing_graph = (
                lambda self, video, source, pos, cache, entry: self.editing_denoise(video, source, pos, cache,
                                                                                     cache_sink=False))
        if avatar:
            # the chunks' video K/V wait in host memory and each block's history comes back to the GPU for its call
            # (the whole cache, ~1.2 GiB a chunk, does not fit 16 GB next to the model); the arithmetic is unchanged
            orig_fwd = VR.DM.DenseAttention.forward

            def fwd(self, video, conditions, history, video_rope, history_rope):
                history = [VR.DM.KV(h.key.to("cuda", non_blocking=True), h.value.to("cuda", non_blocking=True))
                           for h in history]
                return orig_fwd(self, video, conditions, history, video_rope, history_rope)

            VR.DM.DenseAttention.forward = fwd
    if avatar:
        request = ViduS3AvatarBackboneRequest(
            prompt=hidden, prompt_mask=mask, audio_ref=audio_ref, speech_cond=speech_cond, resolution=(height, width),
            duration=duration, seed=seed, cond_video_latent=source, mode="prefill", cache_references=True)
        chunks = 1 + round(duration * 2)
    else:
        request = ViduS3EditingBackboneRequest(
            source_latent=source, prompt=hidden, prompt_mask=mask, reference_latents=refs or (source[:, :, :1],),
            seed=seed, video_latent_size=(height // 16, width // 16), mode="prefill")
        chunks = source.shape[2]
    low = []
    for index in range(chunks):
        if avatar and index > 0:
            request = replace(request, prompt=None, prompt_mask=None)  # one caption: set once
        o = model.infer(request).video_latent
        if avatar and not pro:
            model.cache = tuple(VR.DM.ChunkKV([VR.DM.KV(v.key.cpu(), v.value.cpu()) for v in part.video], part.audio)
                                for part in model.cache)
            torch.cuda.empty_cache()
        elif not pro:
            model.editing_cache = tuple([VR.DM.KV(kv.key.cpu(), kv.value.cpu()) for kv in part]
                                        for part in model.editing_cache)
            torch.cuda.empty_cache()
        low.append(o.cpu())
        save(out / f"low_{index}.f32", o[0].flatten(2).permute(1, 2, 0))
        request = replace(request, mode="decode")
        print(f"chunk {index} {tuple(o.shape)}", file=sys.stderr, flush=True)
    model.release() if hasattr(model, "release") else None
    del model
    gc.collect()
    torch.cuda.empty_cache()
    state = {"low": low, "avatar": avatar, "task": task, "seed": seed, "expected": expected, "info": info,
             "hr_reference": hr_reference if avatar else None, "audio_ref": audio_ref if avatar else None,
             "audio": audio if avatar else None}
    if kw.get("stage") == "backbone":
        torch.save(state, out / "state.pt")
        print("backbone done: state.pt", flush=True)
        return
    refine_decode(state, refiner, root, vae_path, out)


def mem(what):
    print(f"[mem] {what}: {torch.cuda.memory_allocated() / 2**30:.2f} GiB allocated, "
          f"{torch.cuda.max_memory_allocated() / 2**30:.2f} peak", file=sys.stderr, flush=True)
    torch.cuda.reset_peak_memory_stats()


def refine_decode(st, refiner, root, vae_path, out):
    """validate_transformers' refine_decode + save_result from the backbone's outputs"""
    low, avatar, task, seed, expected, info = (st[k] for k in ("low", "avatar", "task", "seed", "expected", "info"))
    hr_reference, audio_ref, audio = st["hr_reference"], st["audio_ref"], st["audio"]
    seed = st.get("refseed", seed)
    # ---- refine_decode ----
    vae = WVAEProcessor(vae_path, parallel=True, use_light_decoder=True,
                        studentPath=str(Path(root) / "lightvae/decoder.safetensors"), pruning_rate=0.75, use_ema=True,
                        decoder_only=False, dtype="bf16")
    vae.initialize()
    mem("vae loaded")
    # eager forwards instead of the captured CUDA graphs (the same kernels; the graphs' private pools do not fit 16 GB
    # next to the exact attention)
    VR.DR.ViduS3DenseRefiner.forward_cuda_graph = (
        lambda self, state, audio_ref, *, first:
        self.forward_with_positions(state, audio_ref, self.prepare_positions(state, audio_ref)))
    model = VR.DR.ViduS3DenseRefiner(path=refiner, task=task, gemm_backend="int8", device="cuda")
    windows = [torch.cat(low[:2], dim=2), *low[2:]] if avatar else low
    reference = hr_reference if avatar else None
    start, decoded = 0, []
    for index, window in enumerate(windows):
        if avatar:
            a0 = 8 + index * 25
            req = ViduS3AvatarRefinerRequest(video_latent=window, audio_ref=audio_ref[..., a0:a0 + 25],
                                             reference_latent=reference, latent_start=start, seed=seed)
        else:
            req = ViduS3EditingRefinerRequest(window, reference, start, seed)
        model.to("cuda")
        mem(f"window {index} refiner on the GPU")
        refined = model.infer(req).video_latent
        save(out / f"refined_{index}.f32", refined[0].flatten(2).permute(1, 2, 0))
        model.to("cpu")  # the VAE's convolutions at 2x size do not fit next to the refiner on one 16 GB GPU
        torch.cuda.empty_cache()
        mem(f"window {index} refined, refiner parked")
        frames = vae.streaming_decode_chunk(refined[0])
        mem(f"window {index} decoded")
        exp = 1 + 4 * (refined.shape[2] - 1) if index == 0 else 4 * refined.shape[2]
        assert frames.shape[0] == exp, (frames.shape, exp)
        if index + 1 < len(windows):
            reference = vae.encode_single_image(frames[-1:]).transpose(1, 2)
        decoded.append(frames.cpu())
        start += window.shape[2]
        print(f"window {index} -> {frames.shape[0]} frames", file=sys.stderr, flush=True)
    vae.streaming_decode_finish()
    frames = torch.cat(decoded)[:expected]
    u8 = M.frames_from_video(frames.permute(1, 0, 2, 3).unsqueeze(0))  # [F][H][W][3]
    u8.tofile(out / "frames.u8")
    if avatar:
        mux = torch.cat((audio.new_zeros(1, 2, 2000), audio), dim=-1)[..., :expected * 2000]
        save(out / "audio.f32", mux[0])
    info.update(frames=int(u8.shape[0]), out_h=int(u8.shape[1]), out_w=int(u8.shape[2]))
    (out / "info.json").write_text(json.dumps(info))
    print(json.dumps(info))
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    with torch.inference_mode():
        main()
