"""Unified 3-Way Held-Out Zero-Shot Evaluation Suite for H3ChunkNeDO v2 (21.02 MB bf16).

Zero-paging 2-phase design (0 CLIP loads — reuses cached conds!):
  Phase 1 (UNET loaded ONCE):
    1. E7 I2V + Spoken Audio (768x768x56, Turbo 4-step): nedo_v2_i2v_av + sol_nedo_v2_i2v_av
    2. Extreme Close-Up Face (768x768x56, Turbo 4-step): nedo_v2_face + sol_nedo_v2_face
    3. 12-Step Base H3 (512x512x39, NO Turbo LoRA):      base12_baseline vs base12_nedo_v2 (refresh_every=4)
  Phase 2 (UNET unloaded ONCE -> full 16 GB VRAM free, under torch.inference_mode()):
    Decode all videos + audio VAE, mux real AV MP4s, build visual filmstrips & waveform comparisons!
"""
from __future__ import annotations

import gc
import importlib
import importlib.util as _ilu
import json
import os
import subprocess
import sys
import time
import wave
from pathlib import Path

COMFY_ROOT = Path(os.environ.get("COMFYUI_ROOT", "./ComfyUI"))
OUT = Path("./outputs/v2_eval")
CKPT = Path(__file__).resolve().parent.parent / "checkpoints" / "h3_chunk_nedo_v2_b2_27.pt"

sys.path.insert(0, str(COMFY_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "ComfyUI-MiniMaxH3-NeDO"))
os.chdir(str(COMFY_ROOT))
sys.argv = [
    sys.argv[0],
    "--extra-model-paths-config",
    os.environ.get("COMFYUI_EXTRA_MODEL_PATHS", "./extra_model_paths.yaml"),
    "--disable-pinned-memory",
    "--fast",
    "fp16_accumulation",
    "--reserve-vram",
    "2",
]

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import comfy.options
comfy.options.enable_args_parsing()

import comfy.ldm.minimax.model as mm_model
import comfy.model_management as mm
import comfy.model_prefetch as mpref
import nodes
from comfy_extras.nodes_audio import VAEDecodeAudio
from comfy_extras.nodes_custom_sampler import BasicGuider, BasicScheduler, KSamplerSelect, RandomNoise, SamplerCustomAdvanced
from comfy_extras.nodes_minimax_h3 import MiniMaxH3SigmaShift

from eval_h3_chunk_nedo_768 import load_extra_paths
from __init__ import H3ChunkNeDO

_turbo_spec = _ilu.spec_from_file_location("h3_turbo_mod", str(COMFY_ROOT / "custom_nodes" / "ComfyUI-MiniMax-H3-Turbo" / "__init__.py"))
_turbo_mod = _ilu.module_from_spec(_turbo_spec)
_turbo_spec.loader.exec_module(_turbo_mod)
MiniMaxH3TurboLoRA = _turbo_mod.MiniMaxH3TurboLoRA
MiniMaxH3TurboSampler = _turbo_mod.MiniMaxH3TurboSampler

sys.path.insert(0, str(COMFY_ROOT / "custom_nodes"))
sol_pkg = importlib.import_module("ComfyUI-sol-attn.minimax")
MiniMaxH3SolPatch = sol_pkg.MiniMaxH3MemoryEfficientSolAttentionPatch
MiniMaxH3FusedMod = sol_pkg.MiniMaxH3FusedModulation

CHUNK_START, CHUNK_END = 2, 28


def _save_wav(path: Path, wav_np: np.ndarray, sr: int) -> None:
    if wav_np.ndim == 2:
        wav_np = wav_np.T
    else:
        wav_np = wav_np[:, None]
    pcm16 = (np.clip(wav_np, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(pcm16.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm16.tobytes())


def _save_mp4(path: Path, frames_rgb: np.ndarray, fps: int = 24, wav_path: Path | None = None) -> None:
    tmp = path.with_suffix(".silent.mp4") if wav_path else path
    H, W = frames_rgb.shape[1], frames_rgb.shape[2]
    wr = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for fr in frames_rgb:
        wr.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    wr.release()
    if wav_path and wav_path.exists():
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(tmp), "-i", str(wav_path),
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-shortest", str(path),
        ]
        try:
            subprocess.run(cmd, check=True)
            tmp.unlink(missing_ok=True)
        except Exception:
            if not path.exists() and tmp.exists():
                tmp.rename(path)


def run_sample(
    model,
    cond,
    latent,
    *,
    steps: int,
    seed: int,
    is_turbo: bool,
    nedo_net: H3ChunkNeDO | None = None,
    refresh_every: int = 999,
):
    """Run MiniMax-H3 with optional H3ChunkNeDO v2 (Blocks 2..27 prefetch-skipped)."""
    orig_run_blocks = mm_model.MiniMaxH3Model._run_blocks
    step_counter = [-1]
    step_times: list[float] = []
    sigmas = BasicScheduler.execute(model, "simple", steps, 1.0)[0]
    sigmas_list = [float(s.item()) for s in sigmas[:-1]]
    state = {"h_in_prev": None, "dh_prev": None, "sigma_prev": None, "last_refresh": -999}

    def patched_run_blocks(self_m, h, t_emb, mod_segments, layout, transformer_options):
        step_counter[0] += 1
        si = step_counter[0]
        device = h.device
        ts0 = time.perf_counter()

        rope_freqs = mm_model.rope_rotation_table(self_m.rope_freqs(layout.position_ids, device), h.dtype)
        va, vb, _ = next(s for s in layout.segments if s[2] == "video")
        a_seg = next((s for s in layout.segments if s[2] == "audio"), None)
        aa, ab = (int(a_seg[0]), int(a_seg[1])) if a_seg is not None else (0, 0)
        _tl, lt, lh, lw, _at = layout.signature
        grid = (int(lt), int(lh // 2), int(lw // 2))
        sigma_cur = sigmas_list[min(si, len(sigmas_list) - 1)]
        sigma_prev = state["sigma_prev"] if state["sigma_prev"] is not None else sigma_cur
        state["sigma_prev"] = sigma_cur

        do_skip = (
            nedo_net is not None
            and si >= 1
            and state["dh_prev"] is not None
            and (si - state["last_refresh"]) < refresh_every
        )
        active_indices = (
            [i for i in range(len(self_m.blocks)) if not (CHUNK_START <= i < CHUNK_END)]
            if do_skip
            else list(range(len(self_m.blocks)))
        )
        prefetch_queue = mpref.make_prefetch_queue([self_m.blocks[i] for i in active_indices], device, transformer_options)

        h_chunk_in = None
        injected = False
        for i in active_indices:
            if do_skip and (not injected) and i >= CHUNK_END:
                h_cur_in = h.detach()
                with torch.no_grad():
                    dh_out = nedo_net(
                        h_cur_in, state["h_in_prev"], state["dh_prev"],
                        si, sigma_cur, sigma_prev, va, vb, grid, aa=aa, ab=ab,
                    )
                h = h + dh_out
                state["h_in_prev"] = h_cur_in
                state["dh_prev"] = dh_out
                injected = True

            block = self_m.blocks[i]
            mpref.prefetch_queue_pop(prefetch_queue, device, block, malloc_scope="block")
            transformer_options["block_index"] = i
            if (not do_skip) and (i == CHUNK_START):
                h_chunk_in = h.detach().clone()
            h = block(h, t_emb, mod_segments, rope_freqs, transformer_options=transformer_options)
            if (not do_skip) and (i == CHUNK_END - 1) and (h_chunk_in is not None):
                state["h_in_prev"] = h_chunk_in
                state["dh_prev"] = h.detach() - h_chunk_in
                state["last_refresh"] = si
                h_chunk_in = None

        mpref.prefetch_queue_pop(prefetch_queue, device, None, malloc_scope="block")
        torch.cuda.synchronize()
        step_times.append(round(time.perf_counter() - ts0, 2))
        return h

    mm_model.MiniMaxH3Model._run_blocks = patched_run_blocks
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        noise = RandomNoise.execute(seed)[0]
        guider = BasicGuider.execute(model, cond)[0]
        sampler = MiniMaxH3TurboSampler().get_sampler()[0] if is_turbo else KSamplerSelect.execute("euler")[0]
        with torch.no_grad():
            out_lat = SamplerCustomAdvanced.execute(noise, guider, sampler, sigmas, latent)[0]
        torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
    finally:
        mm_model.MiniMaxH3Model._run_blocks = orig_run_blocks
        state.clear()

    # Copy both video & audio latents to CPU cleanly
    out_cpu = {}
    for k, v in out_lat.items():
        if isinstance(v, torch.Tensor):
            out_cpu[k] = v.detach().cpu()
        elif isinstance(v, list):
            out_cpu[k] = [x.detach().cpu() if isinstance(x, torch.Tensor) else x for x in v]
        else:
            out_cpu[k] = v
    del out_lat
    return wall_s, step_times, out_cpu


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    load_extra_paths()

    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    nedo_v2 = H3ChunkNeDO(**ck["config"]).to(device="cuda", dtype=torch.bfloat16).eval()
    nedo_v2.load_state_dict(ck["state_dict"])
    print(f"[EvalV2] Loaded {CKPT.name} (val_rel_l2={ck.get('val_rel_l2'):.4f}, v_cos={ck.get('val_cos'):.4f}, a_cos={ck.get('val_a_cos'):.4f})", flush=True)

    c_e7 = torch.load("./outputs/e7_i2v_audio/cached_i2v_av_768x56.pt", map_location="cpu", weights_only=False)
    c_face = torch.load("./outputs/face_stress_768/cached_face_768x56.pt", map_location="cpu", weights_only=False)
    c_base = torch.load("./data/h3_nedo_v2/conds/c0012.pt", map_location="cpu", weights_only=False)

    # =========================================================================
    # PHASE 1: Sample ALL 3 benchmarks with ONE UNET load!
    # =========================================================================
    print("[EvalV2] Phase 1: Loading MiniMax-H3 UNET ONCE...", flush=True)
    base_unet = nodes.UNETLoader().load_unet("minimax_h3_fl2va_pruned_int8_convrot.safetensors", "default")[0]

    turbo_m = getattr(MiniMaxH3TurboLoRA(), MiniMaxH3TurboLoRA.FUNCTION)(
        base_unet, "minimax_h3_turbo_v4_step600_ema.safetensors", 1.0, False
    )[0]
    turbo_m = MiniMaxH3SigmaShift.execute(turbo_m, shift_video=12.0, shift_audio=3.0)[0]

    sol_m = MiniMaxH3SolPatch().patch(
        turbo_m, enabled=True, tau=0.01, min_tokens=4096, strict=False, thresh_type="diag",
        int8_qk=True, int8_pv=False, sink_conditioning="exact_kv", dense_blocks="0,1,49",
    )[0]
    sol_m = MiniMaxH3FusedMod().patch(sol_m, enabled=True)[0]

    sampled = {}

    # Warmup Turbo + Sol
    run_sample(turbo_m, c_face["cond"], c_face["latent"], steps=1, seed=42, is_turbo=True)

    # 1. E7 I2V + Spoken Audio (768x768x56)
    t_s, st, lat = run_sample(turbo_m, c_e7["cond"], c_e7["latent"], steps=4, seed=42, is_turbo=True, nedo_net=nedo_v2)
    sampled["nedo_v2_i2v_av"] = (t_s, st, lat)
    print(f"  [E7 nedo_v2_i2v_av    ] {t_s:5.2f}s steps={st}", flush=True)

    # 2. 768p Extreme Face
    t_s, st, lat = run_sample(turbo_m, c_face["cond"], c_face["latent"], steps=4, seed=42, is_turbo=True, nedo_net=nedo_v2)
    sampled["nedo_v2_face"] = (t_s, st, lat)
    print(f"  [Face nedo_v2_face    ] {t_s:5.2f}s steps={st}", flush=True)

    # Warmup Sol kernel
    run_sample(sol_m, c_face["cond"], c_face["latent"], steps=1, seed=42, is_turbo=True)

    t_s, st, lat = run_sample(sol_m, c_e7["cond"], c_e7["latent"], steps=4, seed=42, is_turbo=True, nedo_net=nedo_v2)
    sampled["sol_nedo_v2_i2v_av"] = (t_s, st, lat)
    print(f"  [E7 sol_nedo_v2_i2v_av] {t_s:5.2f}s steps={st}", flush=True)

    t_s, st, lat = run_sample(sol_m, c_face["cond"], c_face["latent"], steps=4, seed=42, is_turbo=True, nedo_net=nedo_v2)
    sampled["sol_nedo_v2_face"] = (t_s, st, lat)
    print(f"  [Face sol_nedo_v2_face] {t_s:5.2f}s steps={st}", flush=True)

    # 3. 12-Step Base H3 (512x512x39, NO Turbo LoRA!)
    del turbo_m, sol_m
    base_m = MiniMaxH3SigmaShift.execute(base_unet, shift_video=5.0, shift_audio=3.0)[0]
    t_s, st, lat = run_sample(base_m, c_base["cond"], c_base["latent"], steps=12, seed=5012, is_turbo=False, nedo_net=None)
    sampled["base12_baseline"] = (t_s, st, lat)
    print(f"  [Base12 baseline      ] {t_s:5.2f}s steps={st}", flush=True)

    t_s, st, lat = run_sample(base_m, c_base["cond"], c_base["latent"], steps=12, seed=5012, is_turbo=False, nedo_net=nedo_v2, refresh_every=4)
    sampled["base12_nedo_v2"] = (t_s, st, lat)
    print(f"  [Base12 nedo_v2 (r=4) ] {t_s:5.2f}s steps={st}", flush=True)

    # Free UNET + NeDO completely before Phase 2 decode!
    del base_m, base_unet, nedo_v2, c_e7, c_face, c_base
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # PHASE 2: Decode all videos + E7 audio under torch.inference_mode()
    # =========================================================================
    print("[EvalV2] Phase 2: Decoding videos & E7 audio...", flush=True)
    v_vae = nodes.VAELoader().load_vae("minimax_h3_video_vae_fp16.safetensors")[0]
    a_vae = nodes.VAELoader().load_vae("minimax_h3_audio_vae_fp32.safetensors")[0]

    results = {}
    decoded_frames = {}
    decoded_wavs = {}

    with torch.inference_mode():
        for name, (t_s, st, lat_dict) in sampled.items():
            # Split packed [video, audio] nested tensor if present
            s_obj = lat_dict["samples"]
            if hasattr(s_obj, "unbind"):
                v_lat, a_lat = s_obj.unbind()
            else:
                v_lat, a_lat = s_obj, None

            dec_v = nodes.VAEDecode().decode(v_vae, {"samples": v_lat})[0]
            frames = np.clip(dec_v.detach().cpu().float().numpy() * 255.0, 0, 255).astype(np.uint8)
            del dec_v
            decoded_frames[name] = frames

            wav_p = None
            audio_rms = None
            if a_lat is not None and "i2v_av" in name:
                aud = VAEDecodeAudio().decode(a_vae, {"samples": a_lat})[0]
                wf = aud["waveform"][0].detach().cpu().float().numpy()
                sr = int(aud["sample_rate"])
                wav_p = OUT / f"{name}.wav"
                _save_wav(wav_p, wf, sr)
                audio_rms = float(np.sqrt(np.mean(wf ** 2)))
                decoded_wavs[name] = (wf, sr)
                del aud

            _save_mp4(OUT / f"{name}.mp4", frames, fps=24, wav_path=wav_p)
            results[name] = {"wall_s": round(t_s, 2), "steps": st, "audio_rms": round(audio_rms, 4) if audio_rms is not None else None}
            mm.soft_empty_cache()
            torch.cuda.empty_cache()

    # Build visual comparison boards!
    # A. E7 I2V + Spoken Audio filmstrip + waveform comparison vs baseline!
    base_e7_mp4 = Path("./outputs/e7_i2v_audio/baseline_i2v_av.mp4")
    base_e7_wav = Path("./outputs/e7_i2v_audio/baseline_i2v_av.wav")
    if base_e7_mp4.exists():
        cap = cv2.VideoCapture(str(base_e7_mp4))
        b_frs = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            b_frs.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        cap.release()
        b_frs = np.stack(b_frs, axis=0)
        rows = []
        for lbl, frs in [
            ("baseline_i2v_av (36.02s)", b_frs),
            (f"nedo_v2_i2v_av ({results['nedo_v2_i2v_av']['wall_s']}s)", decoded_frames["nedo_v2_i2v_av"]),
            (f"sol_nedo_v2_i2v_av ({results['sol_nedo_v2_i2v_av']['wall_s']}s)", decoded_frames["sol_nedo_v2_i2v_av"]),
        ]:
            idxs = [0, 14, 28, 42, min(54, len(frs) - 1)]
            tiles = []
            for fi in idxs:
                t = cv2.resize(cv2.cvtColor(frs[fi], cv2.COLOR_RGB2BGR), (256, 256), interpolation=cv2.INTER_AREA)
                cv2.putText(t, f"f{fi}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
                tiles.append(t)
            row = np.hstack(tiles)
            cv2.rectangle(row, (0, 224), (420, 256), (12, 12, 16), -1)
            cv2.putText(row, lbl, (8, 246), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 245), 1, cv2.LINE_AA)
            rows.append(row)
        cv2.imwrite(str(OUT / "e7_v2_filmstrip.png"), np.vstack(rows))

    # Waveform comparison
    if base_e7_wav.exists() and decoded_wavs:
        with wave.open(str(base_e7_wav), "rb") as wf_r:
            sr_b = wf_r.getframerate()
            ch_b = wf_r.getnchannels()
            raw_b = np.frombuffer(wf_r.readframes(wf_r.getnframes()), dtype=np.int16).astype(np.float32) / 32767.0
            if ch_b > 1:
                raw_b = raw_b.reshape(-1, ch_b).mean(axis=1)
        fig, axes = plt.subplots(3, 1, figsize=(10, 6), dpi=130, sharex=True)
        axes[0].plot(np.arange(len(raw_b)) / sr_b, raw_b, linewidth=0.5)
        axes[0].set_title(f"Baseline Audio (rms={np.sqrt(np.mean(raw_b**2)):.4f})")
        for ax, k in zip(axes[1:], ["nedo_v2_i2v_av", "sol_nedo_v2_i2v_av"]):
            w_arr, sr_k = decoded_wavs[k]
            mono = w_arr.mean(axis=0) if w_arr.ndim == 2 else w_arr
            ax.plot(np.arange(len(mono)) / sr_k, mono, linewidth=0.5)
            ax.set_title(f"{k} (rms={np.sqrt(np.mean(mono**2)):.4f})")
        fig.tight_layout()
        fig.savefig(OUT / "e7_v2_waveforms.png")
        plt.close(fig)

    # B. Base12 (12-step Base H3) comparison board + PSNR!
    b12 = decoded_frames["base12_baseline"]
    n12 = decoded_frames["base12_nedo_v2"]
    mse12 = float(np.mean((b12.astype(np.float32) - n12.astype(np.float32)) ** 2))
    psnr12 = 99.9 if mse12 < 1e-6 else float(10.0 * np.log10((255.0 ** 2) / mse12))
    sp12 = results["base12_baseline"]["wall_s"] / max(results["base12_nedo_v2"]["wall_s"], 1e-6)
    results["base12_summary"] = {"speedup": round(sp12, 2), "psnr_db": round(psnr12, 2)}
    rows12 = []
    for lbl, frs in [
        (f"base12_baseline ({results['base12_baseline']['wall_s']}s)", b12),
        (f"base12_nedo_v2 ({results['base12_nedo_v2']['wall_s']}s, {sp12:.2f}x, PSNR {psnr12:.1f}dB)", n12),
    ]:
        idxs = [0, 9, 19, 28, len(frs) - 1]
        tiles = [cv2.resize(cv2.cvtColor(frs[fi], cv2.COLOR_RGB2BGR), (256, 256), interpolation=cv2.INTER_AREA) for fi in idxs]
        row = np.hstack(tiles)
        cv2.rectangle(row, (0, 224), (560, 256), (12, 12, 16), -1)
        cv2.putText(row, lbl, (8, 246), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 245), 1, cv2.LINE_AA)
        rows12.append(row)
    cv2.imwrite(str(OUT / "base12_v2_compare.png"), np.vstack(rows12))

    # C. 768p Face Zoom comparison vs existing baseline_warm.mp4!
    base_face_mp4 = Path("./outputs/face_stress_768/baseline_warm.mp4")
    if base_face_mp4.exists():
        cap = cv2.VideoCapture(str(base_face_mp4))
        bf = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            bf.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        cap.release()
        bf = np.stack(bf, axis=0)
        f_tiles = []
        for lbl, frs in [
            ("baseline_face (32.12s)", bf),
            (f"nedo_v2_face ({results['nedo_v2_face']['wall_s']}s)", decoded_frames["nedo_v2_face"]),
            (f"sol_nedo_v2_face ({results['sol_nedo_v2_face']['wall_s']}s)", decoded_frames["sol_nedo_v2_face"]),
        ]:
            mid = cv2.cvtColor(frs[len(frs) // 2], cv2.COLOR_RGB2BGR)
            cr = mid[128:640, 128:640].copy()  # 512x512 1:1 center face crop!
            cv2.rectangle(cr, (0, 0), (512, 34), (12, 12, 16), -1)
            cv2.putText(cr, lbl, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (240, 240, 245), 1, cv2.LINE_AA)
            f_tiles.append(cr)
        cv2.imwrite(str(OUT / "v2_face_zoom.png"), np.hstack(f_tiles))

    (OUT / "v2_eval_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[EvalV2] RESULTS: {json.dumps(results, indent=2)}", flush=True)

    del v_vae, a_vae
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    print(f"[EvalV2] ALL DONE -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
