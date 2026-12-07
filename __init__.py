"""ComfyUI-MiniMaxH3-NeDO: Learned & Zero-Train Early-Chunk Prefetch Skip for MiniMax-H3 Video.

Replaces Blocks 2..27 (52% of MiniMax-H3) on selected denoising steps with either:
  - H3ChunkNeDO (~8.9-28 MB learned spacetime residual optimizer, 1.60x standalone / 1.98x w/ Sol-Attn)
  - Zero-Train Norm-Matched Chunk Reuse (no weights needed, 1.35x standalone / ~1.65x w/ Sol-Attn,
    closest 1:1 match to baseline)

Key features:
  - True prefetch-queue skipping: removes skipped blocks from make_prefetch_queue() to save
    ~10 GB/step of PCIe CPU->GPU weight streaming AND 100% of their Attention + MLP compute.
  - Per-model wrapper (try/finally scoped, zero global monkey-patching).
  - Stacks cleanly with ComfyUI-sol-attn, MiniMaxH3FusedModulation, Turbo LoRA, Fun ControlNet,
    and Plato's Key (ComfyUI-H3-Text-Encoders).
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.ldm.minimax.model as mm_model
import comfy.model_prefetch as mpref
import comfy.patcher_extension


def _soft_clip(x: torch.Tensor) -> torch.Tensor:
    return 10.0 * torch.tanh(x / 10.0)


class _SpacetimeNeDOBlock(nn.Module):
    """One NeDO-style local spacetime message-passing (3D video + 1D audio) + MLP block in bottleneck space."""

    def __init__(self, bottleneck: int, use_audio_conv: bool = False):
        super().__init__()
        self.norm1 = nn.LayerNorm(bottleneck)
        self.dw_conv3d = nn.Conv3d(bottleneck, bottleneck, kernel_size=3, padding=1, groups=bottleneck)
        self.pw_proj = nn.Linear(bottleneck, bottleneck)
        self.use_audio_conv = use_audio_conv
        if use_audio_conv:
            self.dw_conv1d_a = nn.Conv1d(bottleneck, bottleneck, kernel_size=5, padding=2, groups=bottleneck)
            self.pw_proj_a = nn.Linear(bottleneck, bottleneck)
        self.norm2 = nn.LayerNorm(bottleneck)
        self.mlp = nn.Sequential(
            nn.Linear(bottleneck, bottleneck * 2),
            nn.GELU(),
            nn.Linear(bottleneck * 2, bottleneck),
        )

    def forward(
        self,
        z: torch.Tensor,
        va: int,
        vb: int,
        grid: tuple[int, int, int],
        aa: int = 0,
        ab: int = 0,
    ) -> torch.Tensor:
        zn = self.norm1(z)
        lt, lh, lw = grid
        n_v = vb - va
        z_out = z.clone()
        if n_v == lt * lh * lw and n_v > 0:
            v_feat = zn[va:vb].view(1, lt, lh, lw, z.shape[-1]).permute(0, 4, 1, 2, 3).contiguous()
            v_agg = self.dw_conv3d(v_feat).permute(0, 2, 3, 4, 1).reshape(n_v, z.shape[-1])
            z_out[va:vb] = z_out[va:vb] + self.pw_proj(v_agg)
        else:
            z_out = z_out + self.pw_proj(zn)
        if self.use_audio_conv and ab > aa:
            a_feat = zn[aa:ab].unsqueeze(0).transpose(1, 2).contiguous()  # [1, C, Ta]
            a_agg = self.dw_conv1d_a(a_feat).transpose(1, 2).squeeze(0)   # [Ta, C]
            z_out[aa:ab] = z_out[aa:ab] + self.pw_proj_a(a_agg)
        return z_out + self.mlp(self.norm2(z_out))


class H3ChunkNeDO(nn.Module):
    """Supports both v1 (depth=1, 4.4M params) and v2 (depth=2, continuous sigma + 1D audio conv)."""

    def __init__(
        self,
        hidden_dim: int = 5376,
        bottleneck: int = 192,
        depth: int = 1,
        n_steps: int = 8,
        v2_sigma: bool = False,
        use_audio_conv: bool = False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.bottleneck = bottleneck
        self.depth = depth
        self.v2_sigma = v2_sigma
        self.use_audio_conv = use_audio_conv

        self.proj_h = nn.Linear(hidden_dim, bottleneck, bias=False)
        self.proj_dhi = nn.Linear(hidden_dim, bottleneck, bias=False)
        self.proj_dhp = nn.Linear(hidden_dim, bottleneck, bias=True)

        if v2_sigma:
            # Continuous (sigma_cur, sigma_prev, d_sigma, log_ratio) -> works on BOTH Turbo (4 steps) & Base (12-20 steps)!
            self.sig_mlp = nn.Sequential(nn.Linear(4, bottleneck), nn.SiLU(), nn.Linear(bottleneck, bottleneck))
            self.adaln = nn.Linear(bottleneck, bottleneck * 2)
            self.blocks = nn.ModuleList([_SpacetimeNeDOBlock(bottleneck, use_audio_conv=use_audio_conv) for _ in range(depth)])
        else:
            # Exact v1 compatibility (matches h3_chunk_nedo_b2_27.pt)
            self.step_emb = nn.Embedding(n_steps, bottleneck)
            self.sig_mlp = nn.Sequential(nn.Linear(2, bottleneck), nn.SiLU(), nn.Linear(bottleneck, bottleneck))
            self.adaln = nn.Linear(bottleneck, bottleneck * 2)
            self.norm1 = nn.LayerNorm(bottleneck)
            self.dw_conv3d = nn.Conv3d(bottleneck, bottleneck, kernel_size=3, padding=1, groups=bottleneck)
            self.pw_proj = nn.Linear(bottleneck, bottleneck)
            self.norm2 = nn.LayerNorm(bottleneck)
            self.mlp = nn.Sequential(
                nn.Linear(bottleneck, bottleneck * 2),
                nn.GELU(),
                nn.Linear(bottleneck * 2, bottleneck),
            )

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
        step_idx: int,
        sigma_cur: float,
        sigma_prev: float,
        va: int,
        vb: int,
        grid: tuple[int, int, int],
        aa: int = 0,
        ab: int = 0,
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

        if self.v2_sigma:
            d_sig = float(sigma_prev - sigma_cur)
            ratio = float(sigma_cur / max(sigma_prev, 1e-4))
            sig_v = torch.tensor([float(sigma_cur), float(sigma_prev), d_sig, ratio], device=dev, dtype=p_dtype)
            cond = self.sig_mlp(sig_v)
            shift, scale = self.adaln(F.silu(cond)).chunk(2, dim=-1)
            z = z * (1.0 + scale[None, :]) + shift[None, :]
            for blk in self.blocks:
                z = blk(z, va, vb, grid, aa=aa, ab=ab)
        else:
            s_id = torch.tensor(min(max(step_idx, 0), self.step_emb.num_embeddings - 1), device=dev, dtype=torch.long)
            sig_v = torch.tensor([float(sigma_cur), float(1.0 - sigma_cur)], device=dev, dtype=p_dtype)
            cond = self.step_emb(s_id) + self.sig_mlp(sig_v)
            shift, scale = self.adaln(F.silu(cond)).chunk(2, dim=-1)
            z = z * (1.0 + scale[None, :]) + shift[None, :]

            zn = self.norm1(z)
            lt, lh, lw = grid
            n_v = vb - va
            if n_v == lt * lh * lw:
                v_feat = zn[va:vb].view(1, lt, lh, lw, self.bottleneck).permute(0, 4, 1, 2, 3).contiguous()
                v_agg = self.dw_conv3d(v_feat).permute(0, 2, 3, 4, 1).reshape(n_v, self.bottleneck)
                z = z.clone()
                z[va:vb] = z[va:vb] + self.pw_proj(v_agg)
            else:
                z = z + self.pw_proj(zn)
            z = z + self.mlp(self.norm2(z))

        z = self.out_norm(z)
        scale_mult = 1.0 + 0.5 * torch.tanh(self.scale_head(z).float())
        corr = self.corr_head(z).float() * dhp_rms
        return (scale_mult * dh_prev.float() + corr).to(orig_dtype)


class _MultiScale2DBlock(nn.Module):
    """Multi-scale 2D depthwise Conv (d=1 + d=2 -> 9x9 patch context) + MLP for MiniMax-H3-Image."""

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
    """Learned 2D spatial residual optimizer for MiniMax-H3-Image Blocks 2..27 (zero 32x32px camo seams)."""

    def __init__(self, hidden_dim: int = 5376, bottleneck: int = 384, depth: int = 2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.bottleneck = bottleneck
        self.depth = depth
        self.is_image_2d = True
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
        step_idx: int,
        sigma_cur: float,
        sigma_prev: float,
        va: int,
        vb: int,
        grid: tuple[int, int, int],
        aa: int = 0,
        ab: int = 0,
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

        hw = (grid[1], grid[2])
        for blk in self.blocks:
            z = blk(z, va, vb, hw)

        z = self.out_norm(z)
        scale_mult = 1.0 + 0.5 * torch.tanh(self.scale_head(z).float())
        corr = self.corr_head(z).float() * dhp_rms
        return (scale_mult * dh_prev.float() + corr).to(orig_dtype)


_CKPT_CACHE: dict[str, nn.Module] = {}
DEFAULT_CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"


def _list_checkpoints() -> list[str]:
    names = ["(auto - Video v2 / Image 2D)", "(none - zero-train mode)"]
    if DEFAULT_CKPT_DIR.exists():
        names.extend(sorted(p.name for p in DEFAULT_CKPT_DIR.glob("*.pt")))
    return names


def _resolve_auto_ckpt(is_image_model: bool) -> str:
    if is_image_model:
        p = DEFAULT_CKPT_DIR / "h3_image_nedo2d_b2_27.pt"
        return p.name if p.exists() else "(none - zero-train mode)"
    for cand in ("h3_chunk_nedo_v2_b2_27.pt", "h3_chunk_nedo_b2_27.pt"):
        if (DEFAULT_CKPT_DIR / cand).exists():
            return cand
    return "(none - zero-train mode)"


def _load_nedo_ckpt(ckpt_name: str, device: torch.device, is_image_model: bool = False) -> nn.Module | None:
    if ckpt_name.startswith("(auto"):
        ckpt_name = _resolve_auto_ckpt(is_image_model)
    if not ckpt_name or ckpt_name.startswith("(none"):
        return None
    p = Path(ckpt_name) if os.path.isabs(ckpt_name) else (DEFAULT_CKPT_DIR / ckpt_name)
    if not p.exists():
        raise FileNotFoundError(f"[MiniMaxH3-NeDO] Checkpoint not found: {p}")
    key = f"{p.resolve()}::{device}"
    if key not in _CKPT_CACHE:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        sd = ck["state_dict"]
        is_2d = any(".dw1." in k for k in sd.keys())
        net = H3ImageChunkNeDO(**cfg) if is_2d else H3ChunkNeDO(**cfg)
        net = net.to(device=device, dtype=torch.bfloat16).eval()
        net.load_state_dict(sd)
        _CKPT_CACHE[key] = net
    return _CKPT_CACHE[key]


class MiniMaxH3NeDOChunkSkip:
    """Drop-in ComfyUI patch node: Early-Chunk Prefetch Skip (Blocks 2..27) + optional H3ChunkNeDO."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "enabled": ("BOOLEAN", {"default": True}),
                "mode": ([
                    "nedo_s1_plus (Fastest: 1.67x Image / 1.7-2.0x Video)",
                    "nedo_s2_plus (Exact 1:1: 1.48x Image 27dB / 1.35x Video)",
                    "base_h3_stride (Multi-step Base H3: 2.0x)",
                    "zero_train_s2_plus (No weights - Video only)",
                ],),
                "checkpoint": (_list_checkpoints(),),
                "chunk_start": ("INT", {"default": 2, "min": 1, "max": 20}),
                "chunk_end": ("INT", {"default": 28, "min": 4, "max": 32}),
                "refresh_every": ("INT", {"default": 4, "min": 2, "max": 10, "tooltip": "Only used in base_h3_stride mode (run true chunk every N steps)"}),
                "low_vram_cache": ("BOOLEAN", {"default": False, "tooltip": "Keep 230MB chunk cache on CPU RAM instead of VRAM"}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model_patches/minimax_h3"

    def patch(
        self,
        model,
        enabled: bool,
        mode: str,
        checkpoint: str,
        chunk_start: int,
        chunk_end: int,
        refresh_every: int,
        low_vram_cache: bool,
    ):
        if not enabled or chunk_end <= chunk_start:
            return (model,)

        new_model = model.clone()
        # Separate state per CFG branch (cond vs uncond) so non-Turbo CFG > 1.0 works cleanly!
        branch_states: dict[tuple, dict] = {}

        def _get_branch_state(t_opts: dict) -> dict:
            key = tuple(t_opts.get("cond_or_uncond", (0,))) if isinstance(t_opts, dict) else (0,)
            if key not in branch_states:
                branch_states[key] = {
                    "step": -1,
                    "prev_sigma": None,
                    "h_in_prev": None,
                    "dh_prev": None,
                    "in_rms": None,
                    "last_refresh_step": -999,
                }
            return branch_states[key]

        def wrapper(executor, *args, **kwargs):
            # WrapperExecutor.new_class_executor(self._forward, self, ...) passes:
            #   executor.class_obj == self (MiniMaxH3Model), args == (x, timestep, context, transformer_options, ...)
            dm = getattr(executor, "class_obj", None)
            if dm is None and args and isinstance(args[0], mm_model.MiniMaxH3Model):
                dm = args[0]
            if not isinstance(dm, mm_model.MiniMaxH3Model):
                return executor(*args, **kwargs)

            t_opts = args[3] if len(args) > 3 and isinstance(args[3], dict) else kwargs.get("transformer_options", {})
            state = _get_branch_state(t_opts)

            timestep = args[1] if len(args) > 1 else kwargs.get("timestep")
            sigma_cur = float(timestep.flatten()[0].item() / 1000.0) if timestep is not None else 0.0

            # Auto-detect start of a new generation when sigma jumps back up on this CFG branch
            if state["prev_sigma"] is None or sigma_cur >= state["prev_sigma"] - 1e-5:
                state["step"] = 0
                state["last_refresh_step"] = 0
                state["h_in_prev"] = None
                state["dh_prev"] = None
                state["in_rms"] = None
            else:
                state["step"] += 1

            si = state["step"]
            sigma_prev = state["prev_sigma"] if state["prev_sigma"] is not None else sigma_cur
            state["prev_sigma"] = sigma_cur

            is_image_model = "Image" in dm.__class__.__name__

            # Decide whether to skip chunk [chunk_start, chunk_end) on this step
            use_nedo = not mode.startswith("zero_train") and not checkpoint.startswith("(none")
            if mode.startswith("nedo_s2_plus") or mode.startswith("zero_train"):
                do_skip = (si >= 2) and (state["dh_prev"] is not None)
            elif mode.startswith("nedo_s1_plus"):
                do_skip = (si >= 1) and (state["dh_prev"] is not None)
            else:  # base_h3_stride
                do_skip = (si >= 1) and ((si - state["last_refresh_step"]) < refresh_every) and (state["dh_prev"] is not None)

            orig_run_blocks = dm._run_blocks

            def scoped_run_blocks(h, t_emb, mod_segments, layout, transformer_options):
                device = h.device
                rope_freqs = mm_model.rope_rotation_table(dm.rope_freqs(layout.position_ids, device), h.dtype)
                va, vb, _ = next(s for s in layout.segments if s[2] == "video")
                a_seg = next((s for s in layout.segments if s[2] == "audio"), None)
                aa, ab = (a_seg[0], a_seg[1]) if a_seg is not None else (0, 0)
                sig = layout.signature
                if is_image_model:
                    n_v = vb - va
                    # Works for square or rectangular H3-Image latents!
                    if len(sig) >= 4 and int(sig[2] // 2) * int(sig[3] // 2) == n_v:
                        grid = (1, int(sig[2] // 2), int(sig[3] // 2))
                    else:
                        side = int(round(n_v ** 0.5))
                        grid = (1, side, max(1, n_v // max(side, 1)))
                elif len(sig) >= 4:
                    lt, lh, lw = int(sig[1]), int(sig[2]), int(sig[3])
                    grid = (lt, lh // 2, lw // 2)
                else:
                    grid = (1, 1, max(vb - va, 1))

                patches_replace = transformer_options.get("patches_replace", {})
                blocks_replace = patches_replace.get("dit", {})

                if do_skip:
                    active_indices = [i for i in range(len(dm.blocks)) if not (chunk_start <= i < chunk_end)]
                else:
                    active_indices = list(range(len(dm.blocks)))

                active_blocks = [dm.blocks[i] for i in active_indices]
                prefetch_queue = mpref.make_prefetch_queue(active_blocks, device, transformer_options)

                h_chunk_in = None
                injected = False
                nedo_net = _load_nedo_ckpt(checkpoint, device, is_image_model=is_image_model) if (do_skip and use_nedo) else None

                for i in active_indices:
                    if do_skip and (not injected) and i >= chunk_end:
                        h_cur_in = h.detach()
                        dh_p = state["dh_prev"].to(device=device, dtype=h.dtype)
                        if nedo_net is not None and state["h_in_prev"] is not None:
                            h_prev = state["h_in_prev"].to(device=device, dtype=h.dtype)
                            with torch.no_grad():
                                dh_out = nedo_net(h_cur_in, h_prev, dh_p, si, sigma_cur, sigma_prev, va, vb, grid, aa=aa, ab=ab)
                            h = h + dh_out
                            cache_dev = "cpu" if (low_vram_cache or h_cur_in.numel() > 25_000_000) else device
                            state["h_in_prev"] = h_cur_in.to(device=cache_dev, dtype=torch.bfloat16)
                            state["dh_prev"] = dh_out.to(device=cache_dev, dtype=torch.bfloat16)
                        else:
                            # Zero-train norm-matched residual copy
                            cur_rms = float(h_cur_in.float().pow(2).mean().sqrt().clamp_min(1e-6))
                            scale = max(0.75, min(1.25, cur_rms / max(state["in_rms"] or cur_rms, 1e-6)))
                            h = h + dh_p * scale
                        injected = True

                    block = dm.blocks[i]
                    mpref.prefetch_queue_pop(prefetch_queue, device, block, malloc_scope="block")
                    transformer_options["block_index"] = i

                    if (not do_skip) and (i == chunk_start):
                        h_chunk_in = h.detach().clone()

                    if ("double_block", i) in blocks_replace:
                        def block_wrap(bargs):
                            return {
                                "img": block(
                                    bargs["img"], bargs["t_emb"], bargs["mod_segments"], bargs["rope_freqs"],
                                    transformer_options=bargs["transformer_options"], attention=bargs.get("attention"),
                                )
                            }
                        h = blocks_replace[("double_block", i)](
                            {
                                "img": h, "t_emb": t_emb, "mod_segments": mod_segments,
                                "rope_freqs": rope_freqs, "layout": layout, "transformer_options": transformer_options,
                            },
                            {"original_block": block_wrap},
                        )["img"]
                    else:
                        h = block(h, t_emb, mod_segments, rope_freqs, transformer_options=transformer_options)

                    if (not do_skip) and (i == chunk_end - 1) and (h_chunk_in is not None):
                        cache_dev = "cpu" if (low_vram_cache or h_chunk_in.numel() > 25_000_000) else device
                        state["in_rms"] = float(h_chunk_in.float().pow(2).mean().sqrt().clamp_min(1e-6))
                        state["h_in_prev"] = h_chunk_in.to(device=cache_dev, dtype=torch.bfloat16)
                        state["dh_prev"] = (h.detach() - h_chunk_in).to(device=cache_dev, dtype=torch.bfloat16)
                        state["last_refresh_step"] = si
                        del h_chunk_in
                        h_chunk_in = None

                mpref.prefetch_queue_pop(prefetch_queue, device, None, malloc_scope="block")
                return h

            dm._run_blocks = scoped_run_blocks
            try:
                return executor(*args, **kwargs)
            finally:
                dm._run_blocks = orig_run_blocks

        new_model.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
            "minimax_h3_nedo_chunk_skip",
            wrapper,
        )
        return (new_model,)


NODE_CLASS_MAPPINGS = {
    "MiniMaxH3NeDOChunkSkip": MiniMaxH3NeDOChunkSkip,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxH3NeDOChunkSkip": "MiniMax H3 NeDO Chunk Skip (Blocks 2..27)",
}
