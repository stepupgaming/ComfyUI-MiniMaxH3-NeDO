# ComfyUI-MiniMaxH3-NeDO

> [!WARNING]
> **Experimental Research Release:** Everything in this repository (architecture, checkpoints, and ComfyUI node) is experimental and under active R&D. Expect occasional edge cases across unusual resolutions, custom LoRAs, or untested MiniMax-H3 variants. Always verify outputs visually and audibly before using in production pipelines.

**Learned Early-Chunk Residual Cache (`Blocks 2..27` = 52% of MiniMax-H3) for MiniMax-H3 Video & MiniMax-H3 Image.**

> [!NOTE]
> **Technical clarification on naming:** While initially inspired by neural-operator / [NeDO](https://github.com/zhojyu/nedo) concepts, this project is **not** a port of NeDO's teacher-free, closed-loop energy-gradient optimizer. Technically, it is a **supervised, knowledge-distilled spatiotemporal residual cache predictor** (`~10.5M` params trained with MSE + cosine loss against cached H3 `Blocks 2..27` outputs) that enables aggressive early-block skipping while preserving visual and audio fidelity.

`ComfyUI-MiniMaxH3-NeDO` replaces the first 26 deep transformer blocks (`Blocks 2..27`) on selected denoising steps with a `~21 MB` learned spacetime/spatial residual predictor — removing skipped blocks directly from ComfyUI's `make_prefetch_queue()` to eliminate **both ~10 GB/step of PCIe CPU→GPU weight streaming and 100% of their Attention + MLP compute**.

One drop-in ComfyUI node automatically detects **MiniMax-H3 Video** (`MiniMaxH3Model`) vs **MiniMax-H3 Image** (`MiniMaxH3ImageModel`) and loads the matching checkpoint.

---

## Headline Benchmarks (RTX 5070 Ti 16 GB, `int8_convrot`)

### MiniMax-H3 Video (`minimax_h3_fl2va_pruned_int8_convrot.safetensors`)

| Workload | Resolution / Frames | Baseline | `H3ChunkNeDO v2` (Standalone) | **`v2` + `Sol-Attn` + `FusedMod`** | Quality / Notes |
|---|---|---:|---:|---:|---|
| **T2V — 4-Step Turbo (`NVFP4` 12.5 GB, Blackwell)** | `768×768×56` (2.3s) | `34.36s` (`int8`) / `24.04s` (`NVFP4`) | — | **`11.08s` (`3.10×` vs `int8`!)** | **`2.15s/step` on s1–3!** `v2` (trained on `int8`) even sharpens & color-corrects raw `NVFP4`! |
| **T2V — 4-Step Turbo (`int8_convrot`)** | `768×768×56` (2.3s) | `32.12s` | `18.43s` (**`1.74×`**) | **`17.44s` (`1.84×`)** | Razor-sharp pores, lashes, speculars, full motion |
| **I2V + Spoken Audio — 4-Step Turbo** | `768×768×56` (2.3s) | `36.02s` | `22.17s` (**`1.62×`**) | **`20.18s` (`1.78×`)** | Video 10/10; `a_cos = 0.9908` (83% audio error cut vs copy) |
| **Long Video (10.1s!) — 4-Step Turbo** | `512×512×243` (72 lat) | `89.63s` | `60.41s` (`1.48×`, w/ `O(T)` Local-Anchor) | **`43.41s` (`2.06×`)** | Zero seams, `12.35 GB` peak VRAM, 6× zero-shot length |
| **Base H3 (No Turbo LoRA)** | `512×512×39` (12-step) | `21.20s` | **`10.53s` (`2.01×`)** | *(standalone)* | **`PSNR = 27.62 dB`** (`base_h3_stride`, `refresh_every=4`) |

### MiniMax-H3 Image (`minimax_h3_image_pruned_int8_convrot.safetensors`, Native 16 MP = `4096×4096`, 6 Steps)

| Mode | Active Steps Skipped | Wall Time | Speedup | Per-Step Latency (s) | PSNR vs Stock | Visual Verdict (1:1 16 MP) |
|---|---|---:|---:|---|---:|---|
| **`4 MP → 16 MP` C2F + `H3ImageChunkNeDO` (`SamplerLCM 0.9`)** | 4 steps @ 4 MP + 2 steps @ 16 MP (NeDO2D on final step) | `20.84s` | `2.71×` | `4MP: [1.5×4]` · `16MP: [9.1, 5.3]` | *(new seed layout)* | **Fast draft only** — coherent & readable text, but **noticeably softer/blurrier** than native 16 MP |
| **Stock Baseline** | None (all 50 blocks × 6) | `55.00s` | `1.00×` | `[9.16, 9.08, 9.09, 9.10, 9.11, 9.11]` | `99.9 dB` | Ground-truth reference |
| **`nedo_s2_plus` (`H3ImageChunkNeDO`)** | Steps `2, 3, 4, 5` | **`37.23s`** | **`1.48×`** | `[9.17, 9.14, 4.71, 4.68, 4.44, 4.71]` | **`27.16 dB`** | **Exact 1:1 match** — smooth bokeh & skin, zero `32×32 px` camo! |
| **`nedo_s1_plus` (`H3ImageChunkNeDO`)** | Steps `1, 2, 3, 4, 5` | **`33.02s`** | **`1.67×`** | `[9.15, 4.76, 4.45, 4.75, 4.79, 4.78]` | `18.22 dB`* | **Clean 16 MP, zero camo** (*minor Step-1 framing/seed shift only) |
| *Zero-Train Copy (Deprecated for Image)* | Steps `2, 3, 4, 5` | `36.05s` | `1.53×` | `[9.27, 9.11, 4.36, 4.36, 4.36, 4.36]` | `25.58 dB` | **FAIL** — leaves `32×32 px` mottled camo in smooth bokeh/skin |

### Controlled Apples-to-Apples Ablation (`768×768×56`, NVFP4, 4-Step Turbo, Dense Attn, Fixed Seed & Prompt)

Holding seed, prompt, resolution, quantization, sampler, and attention 100% constant across **identical skip schedules**:

| Config | Skipped Blocks | Wall Time | Video PSNR | Video Cos | **Audio Cos** |
|---|---:|---:|---:|---:|---:|
| **`Baseline_50blk`** | `0/50` | `24.00s` (`1.00×`) | `99.90 dB` | `1.0000` | `1.0000` |
| `ZeroCopy_26blk_s23` | `26/50` (`s2,3`) | `18.01s` (`1.33×`) | `23.92 dB` | `0.9750` | `0.6109` |
| `Taylor1_26blk_s23` | `26/50` (`s2,3`) | `18.39s` (`1.31×`) | `23.70 dB` | `0.9746` | `0.6842` |
| **`CNN_v2_26blk_s23` *(same `s23`!)*** | `26/50` (`s2,3`) | `19.25s` (`1.25×`) | **`26.78 dB` (`+2.86 dB`)** | **`0.9836`** | **`0.8602` (`+0.25`)** |
| `ZeroCopy_26blk_s123` *(same `s123`!)* | `26/50` (`s1,2,3`) | `16.22s` (`1.48×`) | `15.26 dB` *(collapsed)* | `0.8722` | `0.5576` |
| **`CNN_v2_26blk_s123` *(same `s123`!)*** | `26/50` (`s1,2,3`) | `16.93s` (`1.42×`) | **`22.42 dB` (`+7.16 dB`)** | **`0.9587`** | **`0.7404` (`+0.18`)** |

---

### Full End-to-End Stack (Prompt → Decoded Output)

Stacking all 3 orthogonal stages (**Plato's Key CLIP** + **`Sol-Attn`** + **`ComfyUI-MiniMaxH3-NeDO`**):

| Stage | Component | What It Accelerates | Speed Impact |
|---|---|---|---|
| **1. Text Encoding (`CLIP`)** | [ComfyUI-H3-Text-Encoders](https://github.com/alisson-anjos/ComfyUI-H3-Text-Encoders) (`Qwen 3.5 9B` `pk_lora`) | Replaces `Qwen3-VL-32B` (`14.6–27 GB`) | `~20s → 0.50s` warm (`cos = 0.956–0.968`, token-0 sink `1.0000`) |
| **2. Active DiT Blocks (`0, 1, 28..49`)** | `ComfyUI-sol-attn` + `FusedMod` *(optional, lossy)* or **SageAttention** *(optional dense FP8/FP4, minor seed shift — not default)* | Attention in remaining 24 blocks | `~1.20×–1.50×` orthogonal speedup |
| **3. Early DiT Chunk (`Blocks 2..27`)** | **`ComfyUI-MiniMaxH3-NeDO`** *(Video & Image)* | Skips 26 blocks (52%) + ~10 GB/step PCIe prefetch | **`1.48×–2.01×`** standalone / **`1.84×–2.06×`** stacked |
| **4. Image Sampling / VAE *(Optional)*** | **`SamplerLCM (s_noise=0.9)`** + `Steppe-H3-to-Flux.2` (FLUX.2 VAE) | Softens plain-`euler` crunchy skin (free!) & removes native VAE grid/seam artifacts | `0s` overhead (`SamplerLCM 0.9`); `Steppe` improves patch FID `2.44 → 1.53` |

- **H3-Video `768×768×56` end-to-end:** `~55–60s` stock → **`~20s` total** (`~2.8×` end-to-end, zero 32B RAM swapping).
- **H3-Image `4096×4096` (16 MP) end-to-end:** `~75–85s` stock → **`~38–41s` total** (`~2.0×` end-to-end).

---

## Why `Blocks 2..27`? (50-Block Architectural Telemetry)

Cross-step token residual cosine profiling across all 50 blocks of **both** MiniMax-H3 Video and MiniMax-H3 Image revealed an identical architectural phase transition at **Block 28**:

- **Blocks `0..1` (Input Conditioning):** Kept dense on every step so the DiT always reads fresh `t_emb` and conditioning.
- **Blocks `2..27` (52% of DiT — High Cross-Step Redundancy):** Cross-step residual cosine stays **`0.85–0.995`**. Removing these 26 blocks from `make_prefetch_queue()` cuts both PCIe weight streaming (~10 GB/step) and compute in half.
- **Blocks `28..47` (Sacred Detail Zone):** Cross-step residual cosine plunges to **`0.15–0.55`**. Skipping past Block 27 (`Blocks 2..33`) melts faces, hands, and scene geometry — **Block 28 is a hard cliff**.
- **Blocks `48..49` (Output Projection):** Kept dense on every step.

---

## Model Architectures & Training Stats

All checkpoints live in `checkpoints/` and are auto-selected when `checkpoint = (auto - Video v2 / Image 2D)`:

### 1. `h3_chunk_nedo_v2_b2_27.pt` — MiniMax-H3 Video (`21.02 MB` bf16)
- **Parameters:** `10,512,385` (`bottleneck=384`, `depth=2`)
- **Inductive Bias:** Per-token RMS-normalized `(h_in, Δh_in, Δh_prev)` → continuous `(σ_cur, σ_prev, Δσ, ratio)` AdaLN → **3×3×3 depthwise `Conv3d`** on video tokens + dedicated **`Conv1d(k=5)`** on audio tokens → zero-init residual correction + adaptive scale gate.
- **Dataset:** `500` unique prompts (`440` 4-step Turbo + `44` 12-step Base + `16` permanent held-out Val, including `~130` spoken-dialogue/audio prompts), encoded in `4.2 min` via **Qwen 3.5 9B Plato's Key**.
- **Held-Out Validation Convergence (30 equiv epochs, `grad_accum=4`, `lr=3e-4` warmup→cosine, `119.9 min`):**
  - Video `v_cos`: `0.7604` (copy) → **`0.8456`**
  - Audio `a_cos`: `0.9453` (copy) → **`0.9908`** (**83% of audio cosine error eliminated**)
  - Rollout `rel_l2`: `0.6893` → **`0.5129`** (`turbo = 0.5760`, `base = 0.4612`)

### 2. `h3_image_nedo2d_b2_27.pt` — MiniMax-H3 Image (`21.00 MB` bf16)
- **Parameters:** `10,500,865` (`bottleneck=384`, `depth=2`)
- **Inductive Bias:** Multi-scale 2D depthwise conv (**`Conv2d(k=3, d=1)` + `Conv2d(k=3, d=2)`** = `9×9` patch receptive field) + continuous `σ` AdaLN + **2D spatial-gradient smoothness loss (`L_grad`)** specifically targeting `32×32 px` latent-token boundary seams.
- **Dataset:** `30` diverse `2048×2048` 6-step trajectories (`26` train / `4` val, in-RAM, zero disk bloat), evaluated **zero-shot at 16 MP (`4096×4096` = 4× training resolution)**.
- **Held-Out Validation Convergence (80 epochs, `10.2 min`):**
  - Spatial `cos`: `0.6238` (copy) → **`0.8415`** (`+21.8` pts)
  - Rollout `rel_l2`: `0.8768` → **`0.5328`** (**40% error reduction**, completely eliminating the `32×32 px` camo overlay)

### 3. `h3_chunk_nedo_b2_27.pt` — Video v1 Reference (`8.88 MB` bf16)
- `4,439,425` params (`bottleneck=192`, `depth=1`), trained in `53.7s` on 10 prompts. Superseded by `v2` (kept for reference).

---

## ComfyUI Usage

### Node: `MiniMax H3 NeDO Chunk Skip (Blocks 2..27)` (`model_patches/minimax_h3`)

Place it in your `MODEL` chain right before your sampler:

```text
UNETLoader → (Turbo LoRA) → (Sol-Attn + FusedMod [Video only]) → MiniMax H3 NeDO Chunk Skip → KSampler
```

| Parameter | Default | Description |
|---|---|---|
| `enabled` | `True` | Toggle patch on/off without rewiring |
| `mode` | `nedo_s1_plus` | `nedo_s1_plus` (fastest: `1.67×` Image / `1.74×–2.06×` Video), `nedo_s2_plus` (exact 1:1: `1.48×` Image `27.2 dB`), `base_h3_stride` (`2.01×` multi-step Base H3), `zero_train_s2_plus` (Video fallback) |
| `checkpoint` | `(auto - Video v2 / Image 2D)` | Auto-selects `h3_chunk_nedo_v2_b2_27.pt` for Video and `h3_image_nedo2d_b2_27.pt` for Image |
| `chunk_start` / `chunk_end` | `2` / `28` | Locked at the Block 28 architectural cliff — do not push past `28` |
| `refresh_every` | `4` | Only used in `base_h3_stride` mode (run full `Blocks 2..27` every N steps) |
| `low_vram_cache` | `False` | Offload the ~230 MB chunk cache to CPU RAM if VRAM is tight |

### Installation (When Ready)

1. Clone into ComfyUI's `custom_nodes` directory:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/stepupgaming/ComfyUI-MiniMaxH3-NeDO.git
```

2. Download the checkpoints from [**Releases (`v0.1.0-experimental`)**](https://github.com/stepupgaming/ComfyUI-MiniMaxH3-NeDO/releases/tag/v0.1.0-experimental) and place them into `ComfyUI-MiniMaxH3-NeDO/checkpoints/`:
   - [`h3_chunk_nedo_v2_b2_27.pt`](https://github.com/stepupgaming/ComfyUI-MiniMaxH3-NeDO/releases/download/v0.1.0-experimental/h3_chunk_nedo_v2_b2_27.pt) (`21.02 MB` — MiniMax-H3 Video: Turbo + Base + Audio)
   - [`h3_image_nedo2d_b2_27.pt`](https://github.com/stepupgaming/ComfyUI-MiniMaxH3-NeDO/releases/download/v0.1.0-experimental/h3_image_nedo2d_b2_27.pt) (`21.00 MB` — MiniMax-H3 Image: zero-shot up to 16 MP)

*(Or symlink/junction locally on Windows: `New-Item -ItemType Junction -Path "<COMFYUI_DIR>\custom_nodes\ComfyUI-MiniMaxH3-NeDO" -Target "<REPO_DIR>\ComfyUI-MiniMaxH3-NeDO"`)*

---

## Key Empirical Rules (What Works & What Doesn't)

- **Do NOT push `chunk_end` past `28` (or skip `Blocks 44..48`):** Skipping `Blocks 2..33` melts video faces/anatomy; skipping `Blocks 44..48` on H3-Image causes instant `32×32 px` mosaic pixelation. **Blocks `28..48` are sacred.**
- **Do NOT use `Sol-Attn (tau=1.3)` on Step 0 of H3-Image:** `Sol-Attn` was tuned for temporal video redundancy; dropping long-range 2D spatial attention on Step 0 at `4096×4096` causes multi-face tiling.
- **Do NOT use `zero_train_s2_plus` on H3-Image:** Unlearned residual copy (`cos = 0.62`) stamps `32×32 px` camo patches into smooth bokeh/skin; always use `h3_image_nedo2d_b2_27.pt`.
- **H3-Image crunchy skin (plain `euler`):** Use **`SamplerLCM (s_noise=0.9)`** (zero extra runtime — softens H3-Image's over-crisp `euler` skin cleanly; `ComfyUI-H3-Image-EasyFix` is an alternative at `~1.3×` cost), and optionally **`Steppe-H3-to-Flux.2` + `flux2-vae_small`** for cleaner VAE decode (fewer grid/seam artifacts, patch FID `1.53` vs `2.44`). All stack cleanly with `H3ImageChunkNeDO`.

---

## Repository Layout

```text
ComfyUI-MiniMaxH3-NeDO/
├── __init__.py                         # Drop-in ComfyUI custom node (Video v2 + Image 2D auto-detect)
├── checkpoints/                        # Local bf16 weights (.gitignore'd)
│   ├── h3_chunk_nedo_v2_b2_27.pt       #   21.02 MB — Video v2 (Turbo + Base + Audio)
│   ├── h3_image_nedo2d_b2_27.pt        #   21.00 MB — Image 2D (zero-shot up to 16 MP)
│   └── h3_chunk_nedo_b2_27.pt          #    8.88 MB — Video v1 prototype
├── docs/
│   └── trainingH3NeDo.md               # Complete E0–E12 lab notebook & roadmap
└── scripts/
    ├── collect_v2_overnight.py         # Zero-paging 500/1000-prompt fp8 collector (Qwen 3.5 9B PK)
    ├── train_v2.py                     # RAM-chunked 22x faster HDD trainer (Video v2)
    ├── eval_v2_suite.py                # 3-way held-out zero-shot eval suite
    └── train_eval_h3_image_nedo2d.py   # In-RAM 2D H3-Image trainer + 16 MP zero-shot eval
```

Full experiment logs, ablations, and future plans (E9–E12) are in [`docs/trainingH3NeDo.md`](docs/trainingH3NeDo.md).
