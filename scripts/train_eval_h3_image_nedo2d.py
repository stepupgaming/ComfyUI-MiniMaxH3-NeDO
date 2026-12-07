"""2D H3ImageChunkNeDO Prototype (~8 min end-to-end, ZERO disk bloat!).

1. Encodes 30 diverse 2048x2048 prompts with Qwen 3.5 9B Plato's Key (~15s), unloads CLIP.
2. Collects 30 x 6-step Blocks 2..27 trajectories at 2048x2048 directly into RAM (~4.5 min, ~3.5 GB RAM), unloads UNET.
3. Trains 2D H3ImageChunkNeDO (bottleneck=384, depth=2, multi-scale Conv2d d=1+d=2, continuous sigma,
   PLUS 2D spatial-gradient loss to kill 32x32px patchwork/camo seams!) in RAM for 80 epochs (~90s).
4. Zero-shot evaluates on 16 MP (4096x4096 = 4x training resolution!) "NEDO 2026" portrait:
     - nedo2d_s2345  (skip Steps 2,3,4,5 -> ~36s / 1.52x)
     - nedo2d_s12345 (skip Steps 1,2,3,4,5 -> ~31.5s / 1.75x)
     - nedo2d_s234   (skip Steps 2,3,4, Step 5 full -> ~40.8s / 1.35x)
   Builds 2x2 overview + 1:1 16MP [wrist/hand | right bokeh wall] crops vs 32B Stock Baseline!
"""
from __future__ import annotations

import gc
import importlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

COMFY_ROOT = Path(os.environ.get("COMFYUI_ROOT", "./ComfyUI"))
OUT = Path("./outputs/h3_image_nedo2d")
PREV_16MP = Path("./outputs/h3_image_16mp")
CKPT_OUT = Path(__file__).resolve().parent.parent / "checkpoints" / "h3_image_nedo2d_b2_27.pt"

sys.path.insert(0, str(COMFY_ROOT))
sys.path.insert(0, str(COMFY_ROOT / "custom_nodes"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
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
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.options
comfy.options.enable_args_parsing()

import comfy.ldm.minimax.model as mm_model
import comfy.model_management as mm
import comfy.model_prefetch as mpref
import nodes
from comfy_extras.nodes_custom_sampler import BasicGuider, BasicScheduler, KSamplerSelect, RandomNoise, SamplerCustomAdvanced
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageConditioning

from probe_h3_image import load_h3_image_paths

pk_mod = importlib.import_module("ComfyUI-H3-Text-Encoders.nodes")
PlatosKeyPatchCLIP = pk_mod.PlatosKeyPatchCLIP

CHUNK_START, CHUNK_END = 2, 28

TRAIN_PROMPTS = [
    "Editorial studio portrait of a 35-year-old man with salt-and-pepper beard, soft window light, smooth gray bokeh background, 85mm lens.",
    "Close-up portrait of a young woman with dark skin and gold earrings against a soft cream plaster wall, natural daylight, fine skin pores.",
    "Macro photograph of a porcelain espresso cup on a smooth walnut table, rising steam, soft sunlit cafe bokeh background.",
    "Still life of fresh green pears and a linen napkin on a matte stone countertop, soft morning sidelight, shallow depth of field.",
    "Portrait of an elderly ceramicist holding a handmade clay bowl, weathered hands, warm workshop light, soft blurred shelves behind.",
    "Fashion editorial portrait of a red-haired woman in a beige trench coat standing beside a misty glass window, creamy bokeh.",
    "Close-up of a golden retriever resting its chin on a wooden porch rail, sunlit fur detail, smooth green lawn bokeh.",
    "Architectural photograph of a sunlit minimalist concrete hallway with smooth plaster walls and crisp geometric shadows.",
    "Studio product shot of a matte black camera lens on a smooth light gray seamless backdrop, subtle specular highlights.",
    "Close-up portrait of a smiling barista pouring latte art, clean white apron, warm softly blurred coffee shop interior.",
    "Fine art portrait of a ballet dancer in a soft blush leotard against a smooth overcast studio wall, delicate skin texture.",
    "Macro photograph of morning dewdrops on a pale pink rose petal, ultra-smooth pastel green background bokeh.",
    'Street photography of a sunlit Parisian cafe awning with crisp lettering reading "CAFE FLORE", warm golden hour light.',
    "Close-up of a watchmaker's hands holding a vintage silver pocket watch, soft neutral gray studio background.",
    "Portrait of a young East Asian man wearing wire-rimmed glasses in a bright modern library, smooth warm bokeh.",
    "Overhead flat-lay of an open leather notebook, brass fountain pen, and ceramic mug on a clean light oak desk.",
    "Close-up portrait of a chef garnishing a ceramic plate with fresh herbs, shallow depth of field, clean studio lighting.",
    "Landscape photograph of misty Nordic mountains mirrored in a glass-calm lake at dawn, smooth pastel gradient sky.",
    "Portrait of a young woman in a knit cream sweater outdoors on an overcast autumn day, soft skin tones and blurred trees.",
    "Studio still life of clear glass perfume bottles casting soft caustic light across a smooth white marble surface.",
    "Close-up portrait of a violin player with instrument resting under chin, warm concert hall key light, dark smooth backdrop.",
    'Clean editorial shot of a white canvas tote bag printed with bold black text "STUDIO 2026" hanging on a smooth plaster wall.',
    "Macro photograph of an artisan sourdough loaf with crisp flour-dusted crust on a smooth slate board, warm bakery light.",
    "Portrait of a tattooed florist holding eucalyptus branches in a bright sunlit greenhouse, soft blurred glass behind.",
    "Close-up portrait of a young man looking out a rainy car window, soft water droplets and smooth city twilight bokeh.",
    "Minimalist interior photograph of a linen armchair beside a sheer white curtain with soft diffused morning sunlight.",
    "Portrait of a smiling South Asian woman wearing delicate silver jewelry, warm golden hour light, smooth creamy background.",
    "Macro shot of fresh blueberries and cream in a handmade stoneware bowl, soft daylight, clean pastel tabletop.",
    "Editorial portrait of an architect holding rolled blueprints in a bright studio with smooth white walls, 50mm lens.",
    "Close-up portrait of a serene elderly woman with silver hair in soft window light, crisp eye detail and smooth neutral backdrop.",
]


def _soft_clip(x: torch.Tensor) -> torch.Tensor:
    return 10.0 * torch.tanh(x / 10.0)


class _MultiScale2DBlock(nn.Module):
    """Multi-scale 2D depthwise Conv (d=1 + d=2 -> 9x9 patch context) + MLP to eliminate 32x32px seams."""

    def __init__(self, bottleneck: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(bottleneck)
        self.dw1 = nn.Conv2d(bottleneck, bottleneck, kernel_size=3, padding=1, groups=bottleneck)
        self.dw2 = nn.Conv2d(bottleneck, bottleneck, kernel_size=3, padding=2, dilation=2, groups=bottleneck)
        self.pw = nn.Linear(bottleneck * 2, bottleneck)
        self.norm2 = nn.LayerNorm(bottleneck)
        self.mlp = nn.Sequential(
            nn.Linear(bottleneck, bottleneck * 2),
            nn.GELU(),
            nn.Linear(bottleneck * 2, bottleneck),
        )

    def forward(self, z: torch.Tensor, va: int, vb: int, hw: tuple[int, int]) -> torch.Tensor:
        zn = self.norm1(z)
        lh, lw = hw
        n_v = vb - va
        z_out = z.clone()
        if n_v == lh * lw and n_v > 0:
            feat = zn[va:vb].view(1, lh, lw, z.shape[-1]).permute(0, 3, 1, 2).contiguous()
            a1 = self.dw1(feat)
            a2 = self.dw2(feat)
            agg = torch.cat([a1, a2], dim=1).permute(0, 2, 3, 1).reshape(n_v, z.shape[-1] * 2)
            z_out[va:vb] = z_out[va:vb] + self.pw(agg)
        else:
            z_out = z_out + self.pw(torch.cat([zn, zn], dim=-1))
        return z_out + self.mlp(self.norm2(z_out))


class H3ImageChunkNeDO(nn.Module):
    """Learned 2D spatial residual optimizer for MiniMax-H3-Image Blocks 2..27."""

    def __init__(self, hidden_dim: int = 5376, bottleneck: int = 384, depth: int = 2):
        super().__init__()
        self.proj_h = nn.Linear(hidden_dim, bottleneck, bias=False)
        self.proj_dhi = nn.Linear(hidden_dim, bottleneck, bias=False)
        self.proj_dhp = nn.Linear(hidden_dim, bottleneck, bias=True)
        self.sig_mlp = nn.Sequential(nn.Linear(4, bottleneck), nn.SiLU(), nn.Linear(bottleneck, bottleneck))
        self.adaln = nn.Linear(bottleneck, bottleneck * 2)
        self.blocks = nn.ModuleList([_MultiScale2DBlock(bottleneck) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(bottleneck)
        self.corr_head = nn.Linear(bottleneck, hidden_dim)
        self.scale_head = nn.Linear(bottleneck, 1)
        nn.init.zeros_(self.corr_head.weight)
        nn.init.zeros_(self.corr_head.bias)
        nn.init.zeros_(self.scale_head.weight)
        nn.init.zeros_(self.scale_head.bias)

    def forward(
        self,
        h_in: torch.Tensor,
        h_in_prev: torch.Tensor,
        dh_prev: torch.Tensor,
        sigma_cur: float,
        sigma_prev: float,
        va: int,
        vb: int,
        hw: tuple[int, int],
    ) -> torch.Tensor:
        orig_dtype = h_in.dtype
        dev = h_in.device
        p_dtype = self.proj_h.weight.dtype

        h_rms = h_in.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-5)
        dhp_rms = dh_prev.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-5)
        dh_in = h_in - h_in_prev
        dhi_rms = dh_in.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-5)

        nh = _soft_clip(h_in.float() / h_rms).to(p_dtype)
        ndhi = _soft_clip(dh_in.float() / dhi_rms).to(p_dtype)
        ndhp = _soft_clip(dh_prev.float() / dhp_rms).to(p_dtype)

        z = self.proj_h(nh) + self.proj_dhi(ndhi) + self.proj_dhp(ndhp)
        d_sig = float(sigma_prev - sigma_cur)
        ratio = float(sigma_cur / max(sigma_prev, 1e-4))
        sig_v = torch.tensor([float(sigma_cur), float(sigma_prev), d_sig, ratio], device=dev, dtype=p_dtype)
        shift, scale = self.adaln(F.silu(self.sig_mlp(sig_v))).chunk(2, dim=-1)
        z = z * (1.0 + scale[None, :]) + shift[None, :]
        for blk in self.blocks:
            z = blk(z, va, vb, hw)

        z = self.out_norm(z)
        scale_mult = 1.0 + 0.5 * torch.tanh(self.scale_head(z).float())
        corr = self.corr_head(z).float() * dhp_rms
        return (scale_mult * dh_prev.float() + corr).to(orig_dtype)


def image_chunk_loss(pred: torch.Tensor, target: torch.Tensor, va: int, vb: int, hw: tuple[int, int]):
    p_v, t_v = pred[va:vb].float(), target[va:vb].float()
    t_rms = t_v.pow(2).mean().sqrt().clamp_min(1e-5)
    p_n, t_n = p_v / t_rms, t_v / t_rms
    mse_v = F.mse_loss(p_n, t_n)
    cos_v = F.cosine_similarity(p_v, t_v, dim=-1).mean()

    # 2D spatial-gradient loss on the (lh, lw) grid -> directly suppresses 32x32px patchwork seams!
    lh, lw = hw
    p_2d = p_n.view(lh, lw, -1)
    t_2d = t_n.view(lh, lw, -1)
    gx = F.mse_loss(p_2d[:, 1:] - p_2d[:, :-1], t_2d[:, 1:] - t_2d[:, :-1])
    gy = F.mse_loss(p_2d[1:, :] - p_2d[:-1, :], t_2d[1:, :] - t_2d[:-1, :])
    grad_loss = 0.5 * (gx + gy)

    if va > 0:
        p_o, t_o = pred[:va].float(), target[:va].float()
        to_rms = t_o.pow(2).mean().sqrt().clamp_min(1e-5)
        mse_o = F.mse_loss(p_o / to_rms, t_o / to_rms)
    else:
        mse_o = torch.tensor(0.0, device=pred.device)

    loss = mse_v + 0.35 * (1.0 - cos_v) + 0.5 * grad_loss + 0.25 * mse_o
    rel_l2 = float(((p_v - t_v).norm(dim=-1) / t_v.norm(dim=-1).clamp_min(1e-5)).mean().item())
    return loss, float(cos_v.item()), rel_l2


def collect_2d_traj(model, cond, latent, *, steps: int = 6, seed: int = 100) -> list[dict]:
    orig_run_blocks = mm_model.MiniMaxH3Model._run_blocks
    records = []
    step_counter = [-1]
    sigmas = BasicScheduler.execute(model, "simple", steps, 1.0)[0]
    sigmas_list = [float(s.item()) for s in sigmas[:-1]]

    def patched_run_blocks(self_m, h, t_emb, mod_segments, layout, transformer_options):
        step_counter[0] += 1
        si = step_counter[0]
        device = h.device
        rope_freqs = mm_model.rope_rotation_table(self_m.rope_freqs(layout.position_ids, device), h.dtype)
        va, vb, _ = next(s for s in layout.segments if s[2] == "video")
        n_v = vb - va
        side = int(round(math.sqrt(n_v)))
        hw = (side, side)

        prefetch_queue = mpref.make_prefetch_queue(list(self_m.blocks), device, transformer_options)
        h_in_c = None
        for i, block in enumerate(self_m.blocks):
            mpref.prefetch_queue_pop(prefetch_queue, device, block, malloc_scope="block")
            transformer_options["block_index"] = i
            if i == CHUNK_START:
                h_in_c = h.detach().clone()
            h = block(h, t_emb, mod_segments, rope_freqs, transformer_options=transformer_options)
            if i == CHUNK_END - 1 and h_in_c is not None:
                dh_c = (h.detach() - h_in_c).to(dtype=torch.bfloat16, device="cpu")
                records.append({
                    "step": si,
                    "sigma": sigmas_list[min(si, len(sigmas_list) - 1)],
                    "va": int(va),
                    "vb": int(vb),
                    "hw": hw,
                    "h_in": h_in_c.to(dtype=torch.bfloat16, device="cpu"),
                    "dh": dh_c,
                })
                del h_in_c
                h_in_c = None
        mpref.prefetch_queue_pop(prefetch_queue, device, None, malloc_scope="block")
        return h

    mm_model.MiniMaxH3Model._run_blocks = patched_run_blocks
    try:
        noise = RandomNoise.execute(seed)[0]
        guider = BasicGuider.execute(model, cond)[0]
        sampler = KSamplerSelect.execute("euler")[0]
        with torch.no_grad():
            _ = SamplerCustomAdvanced.execute(noise, guider, sampler, sigmas, latent)[0]
    finally:
        mm_model.MiniMaxH3Model._run_blocks = orig_run_blocks
    return records


def sample_with_nedo2d(model, cond, latent, net: H3ImageChunkNeDO, *, steps: int = 6, seed: int = 42, skip_steps: set[int]):
    orig_run_blocks = mm_model.MiniMaxH3Model._run_blocks
    step_counter = [-1]
    step_times = []
    sigmas = BasicScheduler.execute(model, "simple", steps, 1.0)[0]
    sigmas_list = [float(s.item()) for s in sigmas[:-1]]
    state = {"h_in_prev": None, "dh_prev": None, "sigma_prev": None}

    def patched_run_blocks(self_m, h, t_emb, mod_segments, layout, transformer_options):
        step_counter[0] += 1
        si = step_counter[0]
        device = h.device
        ts0 = time.perf_counter()
        rope_freqs = mm_model.rope_rotation_table(self_m.rope_freqs(layout.position_ids, device), h.dtype)
        va, vb, _ = next(s for s in layout.segments if s[2] == "video")
        n_v = vb - va
        side = int(round(math.sqrt(n_v)))
        hw = (side, side)
        sigma_cur = sigmas_list[min(si, len(sigmas_list) - 1)]
        sigma_prev = state["sigma_prev"] if state["sigma_prev"] is not None else sigma_cur
        state["sigma_prev"] = sigma_cur

        do_skip = (si in skip_steps) and (state["dh_prev"] is not None)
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
                    dh_out = net(h_cur_in, state["h_in_prev"], state["dh_prev"], sigma_cur, sigma_prev, va, vb, hw)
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
        sampler = KSamplerSelect.execute("euler")[0]
        with torch.no_grad():
            out_lat = SamplerCustomAdvanced.execute(noise, guider, sampler, sigmas, latent)[0]
        torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
    finally:
        mm_model.MiniMaxH3Model._run_blocks = orig_run_blocks
        state.clear()

    out_cpu = {"samples": out_lat["samples"].detach().cpu()}
    del out_lat
    return wall_s, step_times, out_cpu


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    load_h3_image_paths()

    # =========================================================================
    # PHASE 1: Encode 30 diverse 2048x2048 prompts with Qwen 3.5 9B PK (~25s)
    # =========================================================================
    print(f"[NeDO2D] Phase 1: Encoding {len(TRAIN_PROMPTS)} 2048x2048 prompts with Qwen 3.5 9B PK...", flush=True)
    t0 = time.perf_counter()
    raw_clip = nodes.CLIPLoader().load_clip("qwen3.5_9b_int8_convrot.safetensors", type="minimax", device="default")[0]
    clip = PlatosKeyPatchCLIP().patch(
        raw_clip, key_file="minimax_h3_32b_pk_lora_qwen3.5_9b.safetensors",
        strength=1.0, apply_to_pooled=False, inject_token0_sink=True,
    )[0]
    encoded = []
    with torch.inference_mode():
        for p in TRAIN_PROMPTS:
            c, lt = MiniMaxH3ImageConditioning.execute(clip, p, width=2048, height=2048)
            encoded.append((c, lt))
    del clip, raw_clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[NeDO2D] Phase 1 DONE ({time.perf_counter()-t0:.1f}s) & CLIP unloaded.", flush=True)

    # =========================================================================
    # PHASE 2: Collect 30 x 6-step trajectories at 2048x2048 in RAM (~4.5 min)
    # =========================================================================
    print("[NeDO2D] Phase 2: Collecting 30 x 6-step 2048x2048 trajectories into RAM...", flush=True)
    t0 = time.perf_counter()
    model = nodes.UNETLoader().load_unet("minimax_h3_image_pruned_int8_convrot.safetensors", "default")[0]
    dataset = []
    for idx, (c, lt) in enumerate(encoded):
        recs = collect_2d_traj(model, c, lt, steps=6, seed=200 + idx)
        dataset.append(recs)
        if (idx + 1) % 6 == 0 or (idx + 1) == len(encoded):
            print(f"  [Collect2D] {idx+1}/{len(encoded)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    del encoded, model
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[NeDO2D] Phase 2 DONE ({time.perf_counter()-t0:.1f}s) & UNET unloaded.", flush=True)

    # =========================================================================
    # PHASE 3: Train H3ImageChunkNeDO in RAM (80 epochs, ~90s!)
    # =========================================================================
    train_data = dataset[:26]
    val_data = dataset[26:]
    device = "cuda"
    cfg = dict(hidden_dim=5376, bottleneck=384, depth=2)
    net = H3ImageChunkNeDO(**cfg).to(device=device, dtype=torch.bfloat16)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"[NeDO2D] Phase 3: Training H3ImageChunkNeDO ({n_params:,} params = {n_params*2/1e6:.2f} MB bf16)...", flush=True)

    @torch.no_grad()
    def eval_val():
        net.eval()
        rels, coss = [], []
        for recs in val_data:
            dh_roll = recs[0]["dh"].to(device)
            for s in range(1, len(recs)):
                rp, rc = recs[s - 1], recs[s]
                pred = net(rc["h_in"].to(device), rp["h_in"].to(device), dh_roll, rc["sigma"], rp["sigma"], rc["va"], rc["vb"], rc["hw"])
                _, cv_val, rl_val = image_chunk_loss(pred, rc["dh"].to(device), rc["va"], rc["vb"], rc["hw"])
                rels.append(rl_val)
                coss.append(cv_val)
                dh_roll = pred
        return sum(coss) / len(coss), sum(rels) / len(rels)

    c0, r0 = eval_val()
    print(f"  [Init Ep00] val cos={c0:.4f} rel_l2={r0:.4f}", flush=True)

    epochs = 80
    opt = torch.optim.AdamW(net.parameters(), lr=4e-4, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(train_data), eta_min=1e-5)
    best_rel = r0
    t_tr = time.perf_counter()

    for ep in range(1, epochs + 1):
        net.train()
        order = list(range(len(train_data)))
        random.shuffle(order)
        for idx in order:
            recs = train_data[idx]
            opt.zero_grad(set_to_none=True)
            dh_roll = recs[0]["dh"].to(device)
            for s in range(1, len(recs)):
                rp, rc = recs[s - 1], recs[s]
                inp_dh = dh_roll if (ep > 5) else rp["dh"].to(device)
                pred = net(rc["h_in"].to(device), rp["h_in"].to(device), inp_dh, rc["sigma"], rp["sigma"], rc["va"], rc["vb"], rc["hw"])
                w_s = 1.5 if s in (1, 5) else 1.0  # extra weight on Step 1 AND final Step 5!
                l_s, _, _ = image_chunk_loss(pred, rc["dh"].to(device), rc["va"], rc["vb"], rc["hw"])
                (w_s * l_s / 5.0).backward()
                dh_roll = pred.detach()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()

        if ep in (1, 10, 20, 40, 60, 80):
            vc, vr = eval_val()
            tag = ""
            if vr < best_rel:
                best_rel = vr
                CKPT_OUT.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"state_dict": net.state_dict(), "config": cfg, "val_cos": vc, "val_rel_l2": vr}, CKPT_OUT)
                tag = " *BEST*"
            print(f"  [Ep {ep:02d}/{epochs}] val cos={vc:.4f} rel_l2={vr:.4f} ({time.perf_counter()-t_tr:.1f}s){tag}", flush=True)

    # Free training data RAM before 16 MP eval!
    del dataset, train_data, val_data, opt, sched
    gc.collect()
    ck = torch.load(CKPT_OUT, map_location="cpu", weights_only=False)
    net.load_state_dict(ck["state_dict"])
    net.eval()

    # =========================================================================
    # PHASE 4: Zero-Shot 16 MP (4096x4096 = 4x res!) Eval on "NEDO 2026"
    # =========================================================================
    print("[NeDO2D] Phase 4: Zero-shot 16 MP (4096x4096) eval...", flush=True)
    ref32 = torch.load(PREV_16MP / "cached_h3_img_16mp.pt", map_location="cpu", weights_only=False)
    cond_32, lat_32 = ref32["cond"], ref32["latent"]
    model = nodes.UNETLoader().load_unet("minimax_h3_image_pruned_int8_convrot.safetensors", "default")[0]

    # Warmup
    sample_with_nedo2d(model, cond_32, lat_32, net, steps=1, seed=42, skip_steps=set())

    eval_cfgs = [
        ("nedo2d_s2345", {2, 3, 4, 5}),
        ("nedo2d_s12345", {1, 2, 3, 4, 5}),
        ("nedo2d_s234", {2, 3, 4}),
    ]
    sampled = []
    for name, sset in eval_cfgs:
        t_s, stimes, lat_cpu = sample_with_nedo2d(model, cond_32, lat_32, net, steps=6, seed=42, skip_steps=sset)
        print(f"  [16MP {name:14s}] {t_s:5.2f}s steps={stimes}", flush=True)
        sampled.append((name, t_s, stimes, lat_cpu))

    del model, net, cond_32, lat_32, ref32
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()

    print("[NeDO2D] Phase 5: Decoding 3 x 16 MP images...", flush=True)
    vae = nodes.VAELoader().load_vae("minimax_h3_image_vae_fp16.safetensors")[0]
    base_32_bgr = cv2.imread(str(PREV_16MP / "baseline_16mp.png"))

    def make_camo_row(lbl: str, bgr: np.ndarray) -> np.ndarray:
        H_i, W_i = bgr.shape[:2]
        c_hand = bgr[int(H_i * 0.72) : int(H_i * 0.72) + 512, int(W_i * 0.14) : int(W_i * 0.14) + 512].copy()
        c_wall = bgr[int(H_i * 0.25) : int(H_i * 0.25) + 512, int(W_i * 0.85) : int(W_i * 0.85) + 512].copy()
        row = np.hstack([c_hand, c_wall])
        cv2.rectangle(row, (6, 6), (720, 40), (12, 12, 16), -1)
        cv2.putText(row, lbl + " | 1:1 [hand/knuckles | right wall]", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 240, 245), 1, cv2.LINE_AA)
        return row

    ov_tiles = []
    ov0 = cv2.resize(base_32_bgr, (512, 512), interpolation=cv2.INTER_AREA)
    cv2.rectangle(ov0, (6, 6), (506, 38), (12, 12, 16), -1)
    cv2.putText(ov0, "32B Stock Baseline: 55.0s (1.00x) | ref", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 245), 1, cv2.LINE_AA)
    ov_tiles.append(ov0)

    camo_rows = [make_camo_row("32B Stock Baseline (55.0s, ref)", base_32_bgr)]
    results = {}

    with torch.inference_mode():
        for name, t_s, stimes, lat_cpu in sampled:
            dec = nodes.VAEDecode().decode(vae, lat_cpu)[0]
            img = np.clip(dec[0].detach().cpu().float().numpy() * 255.0, 0, 255).astype(np.uint8)
            del dec
            bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(OUT / f"{name}.png"), bgr)

            mse = float(np.mean((bgr.astype(np.float32) - base_32_bgr.astype(np.float32)) ** 2))
            psnr = 99.9 if mse < 1e-6 else float(10.0 * np.log10((255.0 ** 2) / mse))
            sp = 55.00 / max(t_s, 1e-6)
            results[name] = {"wall_s": round(t_s, 2), "speedup": round(sp, 2), "steps": stimes, "psnr_db": round(psnr, 2)}
            print(f"  [{name:14s}] {t_s:5.2f}s ({sp:.2f}x) PSNR={psnr:.2f} dB", flush=True)

            lbl = f"{name}: {t_s:.1f}s ({sp:.2f}x) | {psnr:.1f}dB"
            ov = cv2.resize(bgr, (512, 512), interpolation=cv2.INTER_AREA)
            cv2.rectangle(ov, (6, 6), (506, 38), (12, 12, 16), -1)
            cv2.putText(ov, lbl, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 245), 1, cv2.LINE_AA)
            ov_tiles.append(ov)
            camo_rows.append(make_camo_row(lbl, bgr))
            mm.soft_empty_cache()
            torch.cuda.empty_cache()

    cv2.imwrite(str(OUT / "nedo2d_16mp_overview.png"), np.vstack([np.hstack(ov_tiles[:2]), np.hstack(ov_tiles[2:4])]))
    cv2.imwrite(str(OUT / "nedo2d_16mp_hand_wall.png"), np.vstack(camo_rows))
    (OUT / "nedo2d_16mp_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    del vae
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    print(f"[NeDO2D] ALL DONE -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
