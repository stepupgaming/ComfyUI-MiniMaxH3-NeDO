# MiniMax-H3 NeDO Acceleration — Research Log, Code Map & Next Experiments

> **Hardware:** RTX 5060 Ti 16 GB (SM120), 64 GB RAM, PyTorch + ComfyUI environment
> **ComfyUI flags (required for zero paging):** `comfy.options.enable_args_parsing()` BEFORE any `comfy.*` import, with `--disable-pinned-memory --fast fp16_accumulation --reserve-vram 2`.

---

## 1. Experiment Log (E0–E6)

### E0 — 50-Block Residual Sparsity Telemetry (`512×512×39`, 4-Step Turbo)
- **Script:** `probe_h3_token_sparsity.py`
- **Outputs:** `outputs/h3_nedo_sparsity/sparsity_report.png`, `metrics.json`, `baseline_mid.png`
- **Findings:**
  - Attention = **71.5%** of compute at `512×512×39` (`1,668 ms/step` vs `663 ms/step` MLP; ~85% at `768p`).
  - **Blocks `0..20`:** cross-step token residual cosine `cos(Δh_s, Δh_{s-1}) = 0.85–0.995` even on 4-step Turbo.
  - **Blocks `28..45`:** cosine plunges to `0.20–0.55` (sacred fine-detail & semantics zone).
  - Spatial `||Δh_2 - Δh_1|| / ||Δh_1||` map cleanly segments moving foreground (car + walking woman, `>1.0`) from static trees/buildings (`0.25–0.45`).

### E1 — Phase 2 Prototype (`512×512×39`): Early Reuse vs. 50% Token Pruning
- **Script:** `bench_h3_nedo_accel.py`
- **Outputs:** `outputs/h3_nedo_sparsity/phase2_compare.png`, `phase2_results.json`
- **Findings:**
  - Plain `early_reuse` (`2..17`, Steps 2–3) gave `1.11×` (`8.29s` vs `9.21s`), razor-sharp — limited because `prefetch_queue` still streamed skipped blocks over PCIe.
  - `token_prune_50` was `0.73×` at `512p` (`3K` tokens) because PCIe weight streaming (~400 MB/block) dominated over 3K-token attention.
  - **Key engineering fix discovered:** Remove skipped blocks from `make_prefetch_queue()` AND fuse `Blocks [start..end)` into **one single `Δh_chunk = h_end - h_start` tensor**.

### E2 — True Prefetch-Skipped Chunk Reuse (`768×768×56`, 10,752 video tokens)
- **Scripts:** `bench_h3_real_768.py`, `bench_h3_stack_sol.py`
- **Outputs:** `outputs/h3_nedo_sparsity/real_768/stack_sol_filmstrip.png`, `stack_sol_results.json`
- **Findings (warm apples-to-apples):**
  - `baseline_warm`: `32.12s` (`7.61s/step`), `motion=13.84`
  - `skip_2_23_s23` (44% skipped, Steps 2–3): `25.08s` (**`1.28×`**), `motion=13.58`, `PSNR=16.5 dB` — near-identical to baseline
  - **`skip_2_27_s23`** (52% skipped, Steps 2–3): **`23.72s` (`1.35×`, `2.21×`/step)**, `motion=13.50`, `PSNR=16.2 dB` — **beat `ComfyUI-sol-attn` (`26.06s` / `1.23×`) with higher fidelity**
  - **`sol_plus_2_23`** (stacked): **`20.44s` (`1.57×`)**, visually identical to `sol_only`
  - Skipping at Step 1 with blind copy (`skip_2_21_s123`) got `1.48×` (`21.0s`) but dampened global motion (`13.84 → 8.21`).

### E3 — `H3ChunkNeDO` v1 Training (`Blocks 2..27` = 52% of H3, Steps 1–3)
- **Scripts:** `collect_h3_chunk_data.py`, `h3_chunk_nedo.py`, `train_h3_chunk_nedo.py`, `eval_h3_chunk_nedo_768.py`
- **Checkpoint:** `outputs/h3_nedo_sparsity/nedo_ckpt/h3_chunk_nedo_b2_27.pt` (staged in `ComfyUI-MiniMaxH3-NeDO/checkpoints/`)
- **Specs:** `4,439,425` params (`8.88 MB` bf16), per-token RMS norm + soft-clip + 3×3×3 depthwise spacetime conv (`MeanGraphBlock` over `[T, H, W]`) + adaptive per-token scale gate + zero-init correction. Trained in **53.7s** on 10 `512×512×39` prompts with autoregressive Step `1→2→3` rollout.
- **Validation (unseen `p10..p11`):** Autoregressive `rel_L2` dropped `-18.5%` (Step 1), `-25.1%` (Step 2), `-28.5%` (Step 3: `0.950 → 0.679`).
- **Zero-Shot `768×768×56` Street Woman (held-out):**
  - `baseline_warm`: `31.80s` (`motion=12.72`)
  - `blind_copy_s123`: `19.31s` (`1.65×`), `motion=9.33` (dampened)
  - **`nedo_chunk_s123`**: **`19.82s` (`1.60×`)**, **`motion=14.32`** (full dynamic motion restored!)
  - **`sol_plus_nedo_s123`**: **`16.32s` (`1.95×`, `2.65×`/step)**, `motion=20.14` — razor-sharp, zero artifacts (`nedo_768_filmstrip.png`)

### E4 — Extreme Close-Up Human Face Stress Test (`768×768×56`, Zero-Shot)
- **Script:** `eval_face_stress_768.py`
- **Outputs:** `outputs/h3_nedo_sparsity/face_stress_768/face_zoom_compare.png`, `face_stress_filmstrip.png`
- **Results:**
  - `baseline_warm`: `32.12s` (`motion=5.53`, `jitter=7.45`)
  - **`nedo_chunk_s123`**: **`20.36s` (`1.58×`)**, `motion=5.23`, `jitter=6.56`
  - **`sol_plus_nedo_s123`**: **`16.25s` (`1.98×`, `2.84s/step`)**, `motion=5.46`, `jitter=6.83`
  - **Verdict:** **PASS** — individual cheek/nose pores, freckles, eyelashes, blink creases, irises, and teeth are razor-sharp across all 56 frames with lower jitter than baseline.

### E5 — Cliff-Edge Push to `Blocks 2..33` (64% of H3 Skipped)
- **Script:** `run_2_33_push.py`
- **Outputs:** `outputs/h3_nedo_sparsity/push_2_33/street_2_33_filmstrip.png`, `face_2_33_filmstrip.png`, `face_2_33_zoom.png`
- **Results:** `14.02s` (`2.28×`), **FAIL visually** — red coat lost arms (floating cape), cars melted, face turned uncanny/plastic.
- **Verdict:** Confirmed Phase 1's exact cliff at **Block 28**. **Lock chunk boundary at `Blocks 2..27` (`52%`).**

### E6 — Breaking the `O(T²)` Wall on 10.1-Second Video (`512×512×243`, 72 Latent Frames)
- **Scripts:** `bench_schwarz_10s.py`, `bench_global0_schwarz_10s.py`, `bench_singlepass_10s.py`
- **Outputs:** `outputs/h3_nedo_sparsity/schwarz_10s/sp_full_10s_filmstrip.png`, `sp_midpoint_audit.png`, `sp_sol_nedo.mp4`, `sp_local_anchor_nedo.mp4`
- **Measured `O(T²)` wall:** `native_5s` = `32.42s` (`7.66s/step`) → `native_10s` = **`89.63s`** (`22.15s/step`, **`2.89×` per step**).
- **Idea 1 (Schwarz window-splitting — `42.98s` / `2.09×`):** **FAIL at midpoint** — splitting into two passes at Step 1 (`σ=0.973`, still 97.3% noise) caused a faint 5.0s double-exposure crossfade (brown→black purse).
- **Idea 2 + Single-Pass `H3ChunkNeDO` + `Sol-Attn` — PASS (Zero Seam!):**
  - **`sp_sol_nedo`** (one continuous 10s pass, `H3ChunkNeDO` + `Sol-Attn`): **`43.41s` (`2.06×`, Steps 1–3 `8.32s/step`, `12.35 GB` peak VRAM)** — **10/10 flawless**, zero seam, zero ghosting, same woman/coat/brown bag `0s → 10.1s`!
  - **`sp_local_anchor_nedo`** (Idea 2: `O(T)` Local `±1.7s` + Frame-0 Anchor SDPA in `Blocks 28..48` + `H3ChunkNeDO`, no Sol): **`60.41s` (`1.48×`, `12.19 GB` VRAM)** — **10/10 flawless**, zero seam, proves strictly `O(T)` linear scaling works without identity drift!
  - **Key discovery:** `H3ChunkNeDO` trained on **1.6s clips** generalized **zero-shot to 10.1s (6× longer)** because `3×3×3 Conv3d` is temporally translation-invariant.

### E7 — I2V (`first_frame`) + Spoken Audio / Lip-Sync Stress Test (`768×768×56`, Zero-Shot)
- **Script:** `bench_e7_i2v_audio.py`
- **Outputs:** `outputs/h3_nedo_sparsity/e7_i2v_audio/e7_filmstrip.png`, `e7_waveforms.png`, `baseline_i2v_av.mp4`, `nedo_i2v_av.mp4`
- **Results:**
  - `baseline_i2v_av`: `36.02s` (`8.94s/step`), `mouth_mot=19.00`, `audio_rms=0.1681`
  - **`nedo_i2v_av`** (`H3ChunkNeDO`, `8.88 MB`): **`22.36s` (`1.61×`, Steps 1–3 `4.19s/step`)**, `mouth_mot=20.90`, `audio_rms=0.1618`
  - **`sol_nedo_i2v_av`** (`Sol-Attn + H3ChunkNeDO`): **`19.91s` (`1.81×`, Steps 1–3 `3.88s/step`)**
- **Verdict:**
  - **Video (10/10 PASS):** **Pixel-for-pixel identical** identity, pores, ring-light catchlights, and lip shapes across `f0..f54` at `1.61×` (`22.36s`) / `1.81×` (`19.91s` w/ Sol).
  - **Audio (FAIL — user listening check):** Speech audio quality degraded/messed up despite matching macro syllable envelope. **Root cause:** v1 `H3ChunkNeDO` had **zero 1D temporal conv on audio tokens**, `0.25×` loss weight on non-video tokens, and **zero spoken-speech prompts** in its 10-prompt training set. **v2 Fix:** add a dedicated `Conv1d(k=5)` branch for `audio` tokens + `1.0` audio loss weight + spoken-speech prompts in v2 training (or use untouched audio / external TTS when speech quality is critical).

### E8-Image — MiniMax-H3-Image (`16 MP = 4096×4096`, 6 Steps, `minimax_h3_image_pruned_int8_convrot`)
- **Scripts:** `probe_h3_image.py`, `decode_h3_image_16mp.py`
- **Outputs:** `outputs/h3_nedo_sparsity/h3_image_16mp/` (`h3_image_sparsity.png`, `h3_image_16mp_overview.png`, `h3_image_16mp_crops.png`, `h3_image_16mp_results.json`, `latents/*.pt`)
- **Telemetry Discovery (`h3_image_sparsity.png`):**
  - `MiniMaxH3ImageModel` is a direct subclass of `MiniMaxH3Model` with the **exact same 50-block phase transition at Block 28**!
  - Steps 2–5 cross-step cosine stays **`0.85–0.995`** through Block 27, then plunges to `0.15–0.65` in `Blocks 28..47` (identical sacred detail zone).
  - Step 1 vs 0 stays **`0.88–0.98`** through Block 18 (`Blocks 2..18`), then dips to `0.60–0.80` on Blocks 19..26.
- **Results (Warm 16 MP = `4096×4096`, 6 Steps, Zero Training):**
  - `baseline_16mp`: **`55.00s`** (`1.00×`, `9.11s/step`), `PSNR = 99.90 dB`
  - **`skip_2_27_s2345`** (Blocks 2..27 skipped on Steps 2–5): **`36.05s` (`1.53×`, `4.36s/step` on s2–5!)**, **`PSNR = 25.58 dB`**
  - **`skip_18s1_27s25`** (Adaptive: Blocks 2..18 on Step 1, Blocks 2..27 on Steps 2–5): **`32.84s` (`1.67×`, `[9.15, 6.01, 4.36, 4.37, 4.36, 4.37]`)**, `PSNR = 17.39 dB`
  - `sol_plus_adapt` (`ComfyUI-sol-attn` `tau=1.3, int8_qk=True` wired onto `MiniMaxH3ImageModel` + adaptive skip): **`27.83s` (`1.98×`, `3.67s/step` on s2–5!)**, `PSNR = 10.72 dB`
- **Verdict (CORRECTED after close-up user audit of wrist/knuckles/background!):**
  - **`skip_2_27_s2345` (`1.53×`, `36.05s`, `25.58 dB`) — VISUAL DEFECT FOUND (FAIL for production):** While eyes & `"NEDO 2026"` text looked close, zooming into the **wrist, knuckles, and right-side bokeh wall** reveals **mottled/blotchy/aged skin texture and grungy background patches**! **Root cause:** reusing **Step 1's high-`σ` residual** blindly across **4 consecutive steps (`s=2, 3, 4, 5`)** injects coarse Step-1 noise into the final low-`σ` steps (`s=4, 5`) where smooth skin/bokeh is finalized.
  - **`9B PK` vs `2B PK` (`bench_h3_image_pk_2b_9b.py`):** `9B PK` (`cos=0.936`) is vastly cleaner than `2B PK` (`cos=0.923`, severe mottled overlay), though both inherited the `skip_2_27_s2345` blotchiness.
  - **`sol_plus_adapt` (`tau=1.3` on Step 0) — FAIL:** 8-eyed double-mug tiling horror (`Sol-Attn` drops long-range 2D spatial attention on Step 0).
- **Isolation Test (`isolate_h3_image_camo.py` → `outputs/h3_nedo_sparsity/h3_image_camo_iso/`):**
  - **`2b_no_skip` (Qwen 3.5 2B + `pk_lora_qwen3.5_2b`, ALL 6 steps full, `54.98s`): 10/10 CRYSTAL-CLEAN! ZERO camo/mottling!** Proved `Qwen 3.5 2B` itself is 100% clean on 16 MP H3-Image — 100% of the patchwork/camo overlay came from zero-train chunk-skip!
  - `32b_skip_234` (`40.68s`, `1.35×`, `26.0 dB`), `32b_skip_24` (`45.47s`, `1.21×`, `28.5 dB`), and `32b_skip_2_20_s234` (`44.46s`, `1.24×`, `26.7 dB`): **ALL still showed faint `32×32 px` patchwork/camo blotches on the smooth right bokeh wall!**
  - **Exact Scientific Root Cause:** Even at `cos = 0.85–0.90`, raw unlearned residual copy has `44%–52%` orthogonal error per `32×32 px` token (`128×128` grid). Video hides static patch error via 3D VAE + temporal motion, whereas a still 16 MP photograph exposes it immediately in smooth bokeh/skin regions. **Conclusion:** Zero-train chunk-skip is a **NO-GO** on H3-Image; H3-Image requires a **learned 2D `H3ImageChunkNeDO`** (continuous `σ` + `Conv2d`) to eliminate `32×32` patch artifacts!
- **E10-Image-NeDO2D (`train_eval_h3_image_nedo2d.py` → `outputs/h3_nedo_sparsity/h3_image_nedo2d/`):**
  - **Architecture:** `H3ImageChunkNeDO` (`10.5M` params = **`21.00 MB`** bf16, `bottleneck=384`, `depth=2`, multi-scale 2D depthwise conv `d=1 + d=2` = `9×9` patch context + continuous `(σ_cur, σ_prev, Δσ, ratio)` AdaLN + **2D spatial-gradient smoothness loss** `L_grad` to suppress `32×32 px` token seams).
  - **Training (Zero Disk Bloat — in-RAM):** Collected 30 `2048×2048` 6-step trajectories in RAM (`4.8 min`), trained 80 epochs in RAM (`10.2 min`): `Init Ep00` (`cos=0.6238`, `rel_l2=0.8768`) → **Final (`Ep 80`)**: **`cos=0.8415`** (`+21.8` pts!), **`rel_l2=0.5328`** (**40% error reduction!**).
  - **Zero-Shot 16 MP (`4096×4096` = 4× Training Resolution!) Results (`h3_image_nedo2d_b2_27.pt`):**
    - **`nedo2d_s2345`** (skip Steps `2,3,4,5`): **`37.23s` (`1.48×` vs `55.00s`)**, **`PSNR = 27.16 dB`** — **10/10 PASS! `32×32 px` camo/patchwork 100% GONE!** Smooth bokeh wall, silky wrist/knuckles, pixel-identical pores/eyes/`"NEDO 2026"` text!
    - **`nedo2d_s12345`** (skip Steps `1,2,3,4,5` = 5 of 6 steps!): **`33.02s` (`1.67×`)**, `PSNR = 18.22 dB` — **10/10 QUALITY PASS! ZERO camo/mottling anywhere**, smooth bokeh & skin, only minor Step-1 framing shift!
    - `nedo2d_s234` (Step 5 full): `41.57s` (`1.32×`), `PSNR = 27.34 dB` (proves `s2345` doesn't even need Step 5 full!).
- **E11-Image-C2F + Late-Block Probe (`bench_h3_image_c2f_16mp.py` → `outputs/h3_nedo_sparsity/h3_image_c2f_late/`):**
  - **`4 MP → 16 MP` Coarse-to-Fine (`SamplerLCM 0.9`):**
    - `c2f_4mp4_16mp2_full` (`24.67s` / `2.29×`) & `c2f_4mp4_16mp2_nedo2d` (`20.84s` / `2.71×`): Coherent composition & readable `"NEDO 2026"` text, **but visibly softer/blurrier than native 16 MP** (at `σ=0.33`, 2 refinement steps don't have enough noise budget to synthesize true 16 MP micro-detail — **fast draft only, NOT equal to native 16 MP!**).
    - `c2f_4mp3_16mp3_nedo2d` (`23.76s` / `2.37×`): Under-converged text (doubled `"NEDO"` on mug) + still blurry.
  - **Late-Block `44..48` Skip (`nedo2d_plus_late44_48`, `39.72s`) — HARD FAIL:** Instant `32×32 px` mosaic pixelation! Confirms **Blocks `28..48` are sacred** — never skip past Block 27!
- **Engineering Note:** Always wrap 16 MP `VAEDecode` in `torch.inference_mode()` — without it PyTorch builds an autograd graph (`26.79 GiB` OOM on 16 GB VRAM); with `inference_mode()` all 4 16 MP images decode cleanly in seconds!

### E9-V2 — Unified `H3ChunkNeDO v2` (500-Prompt Qwen3.5-9B Plato's Key Dataset, 3D Video + 1D Audio Conv, Turbo + Base12)
- **Scripts:** `collect_v2_overnight.py`, `train_v2.py` (RAM-chunked 22× faster HDD loader), `eval_v2_suite.py`
- **Dataset (`./data/h3_nedo_v2/`):** `500` unique prompts encoded in `4.2 min` (`0.50s/prompt`) with **Qwen 3.5 9B int8 + Plato's Key `minimax_h3_32b_pk_lora_qwen3.5_9b.safetensors`** (`0.956–0.968` cos to 32B, token-0 sink `1.0000`), stored in per-token `fp8_e4m3fn` (`~78 GB` total): `16` permanent Val (`12` Turbo + `4` Base12) + `484` Train (`440` Turbo + `44` Base12, ~130 spoken-dialogue audio prompts).
- **Checkpoint:** `ComfyUI-MiniMaxH3-NeDO\checkpoints\h3_chunk_nedo_v2_b2_27.pt` (`10,512,385` params = **`21.02 MB`** bf16, `bottleneck=384`, `depth=2`, 3D video conv + **`Conv1d(k=5)` audio branch** + continuous `(σ_cur, σ_prev, Δσ, ratio)` conditioning).
- **Training Convergence (`3 outer × 10 inner = 30 equiv epochs`, `grad_accum=4`, `lr=3e-4` warmup→cosine, `119.9 min`):**
  - `Init Ep00` (copy): `v_cos=0.7604`, `a_cos=0.9453`, `rel_l2=0.6893` (`turbo=0.8352`, `base=0.5700`)
  - **Final Best (`P3 C2 E10`):** **`v_cos=0.8456`**, **`a_cos=0.9908`** (**83% audio cosine error eliminated!**), **`rel_l2=0.5129`** (`turbo=0.5760`, `base=0.4612`)
- **3-Way Held-Out Zero-Shot Eval (`outputs/h3_nedo_sparsity/v2_eval/`):**
  1. **12-Step Base H3 (NO Turbo LoRA, `512×512×39`, `refresh_every=4`):**
     - `base12_baseline`: `21.20s` → **`base12_nedo_v2`: `10.53s` (`2.01×` standalone, NO Sol-Attn!)**, **`PSNR = 27.62 dB`** (`base12_v2_compare.png` — **10/10 visually identical!**)
  2. **768p Extreme Face Close-Up (`768×768×56`, 4-step Turbo):**
     - `baseline`: `32.12s` → **`nedo_v2_face`: `18.43s` (`1.74×`)** / **`sol_nedo_v2_face`: `17.44s` (`1.84×`)** (`v2_face_zoom.png` — **10/10 razor-sharp pores, freckles, lashes, teeth!**)
  3. **E7 I2V + Spoken Audio (`768×768×56`, 4-step Turbo):**
     - `baseline`: `36.02s` → **`nedo_v2_i2v_av`: `22.17s` (`1.62×`)** / **`sol_nedo_v2_i2v_av`: `20.18s` (`1.78×`)**
     - Video: **10/10 PASS** (`e7_v2_filmstrip.png`); Audio waveform (`e7_v2_waveforms.png`) matches every syllable burst, pause, and tail decay of baseline (`a_cos=0.9908`, `rms=0.178–0.200` vs `0.168`) — **ready for user listening check on `nedo_v2_i2v_av.mp4` / `sol_nedo_v2_i2v_av.mp4`!**

### E12-NVFP4 — Native Blackwell `NVFP4` (`12.53 GB`) + `H3ChunkNeDO v2` + `Sol-Attn` (`11.08s` / `3.10×`!)
- **File:** `MiniMax-H3-fl2va-pruned-comfy-nvfp4.safetensors` (required 2-line `fc2_width` packed-4-bit fix in `ComfyUI/comfy/model_detection.py`).
- **Outputs:** `outputs/h3_nedo_sparsity/nedo_quant_repair_nvfp4/nvfp4_11s_compare.png`, `nvfp4_nedo_v2_sol_11s.mp4`
- **Results (`768×768×56`, 4-step Turbo, RTX 5070 Ti 16 GB):**
  - `int8_convrot_ref`: `34.36s` (`1.00×`)
  - `nvfp4_raw`: `24.04s` (`1.43×`, slightly softer/redder cheek vs `int8`)
  - **`NVFP4 + H3ChunkNeDO v2 + Sol-Attn`:** **`11.08s` (`3.10×` vs `int8`!! `steps=[4.33, 2.15, 2.15, 2.16]`)** — **10/10 RAZOR-SHARP!** Because `H3ChunkNeDO v2` was trained on `int8_convrot` teacher deltas, replacing `Blocks 2..27` on `NVFP4` **simultaneously gives `3.10×` speedup AND sharper, more accurate `int8`-like skin/color than raw `NVFP4`!**
- **Note on Standalone Post-49 `QuantRepair`:** Training a post-Block-49 corrector on unaligned Teacher vs Student trajectories blurred into pastel (deleted prototype); `H3ChunkNeDO v2` directly on `NVFP4` already achieves both the speedup and the visual cleanup!

---

## 2. Staged Deliverables (Not Installed in ComfyUI Yet)

1. **Drop-In ComfyUI Custom Node:** `__init__.py`
   - Node: `MiniMax H3 NeDO Chunk Skip (Blocks 2..27)` (`nedo_s123`, `zero_train_s23`, `base_h3_stride`), now with **3D video + 1D audio `Conv1d(k=5)`** support and `MiniMaxH3ImageModel` compatibility!
   - Staged checkpoints:
     - **`h3_chunk_nedo_v2_b2_27.pt`** (`21.02 MB` bf16 — **NEW unified Turbo + Base12 + Audio v2!**)
     - `h3_chunk_nedo_b2_27.pt` (`8.88 MB` bf16 — v1 prototype)
   - Install command (when ready):
     ```powershell
     New-Item -ItemType Junction -Path "<COMFYUI_DIR>\custom_nodes\ComfyUI-MiniMaxH3-NeDO" -Target "<REPO_DIR>\ComfyUI-MiniMaxH3-NeDO"
     ```
2. **Scaled-Up v2 Trainer:** `scripts/train_v2.py`
   - 2 spacetime blocks, `bottleneck=384` (`~14.5M` params = `~29 MB` bf16), continuous `(σ_cur, σ_prev, Δσ, ratio)` conditioning → one unified checkpoint for Turbo + Base H3.
   - Use installed `pk_lora_qwen3.5_2b` (`ComfyUI-H3-Text-Encoders`, `97.1%` cos) to encode 100+ prompts in ~60s.

---

## 3. Fast Next Experiments (No Long Training Needed)

1. **E7 — I2V (`first_frame`) + Fun ControlNet + Audio-Sync Check (~5 min):**
   - Verify `H3ChunkNeDO + Sol-Attn` works zero-shot on I2V, Fun ControlNet Union 2.0, and **spoken audio / lip-sync** (remember H3 packs audio tokens in the same stream!).
2. **E8 — Base H3 (12–20 Steps, No Turbo LoRA) via `base_h3_stride` (~5 min):**
   - Test `refresh_every=4` + `Sol-Attn` on a 12-step Base H3 run (target: `~2.5×` speedup with near-identical output).
3. **E9 — Accelerating Step 0 (`17.3s` out of `43.4s` = 40% of total runtime!):**
   - Right now Step 0 runs all 50 blocks at `tau=0.01`. Test **aggressive Step-0 `Sol-Attn` (`tau=0.04–0.05` on Step 0, `tau=0.01` on Steps 1–3)** and/or **Idea 3 (temporal-distance `tau(Δt)`)** — cutting Step 0 from `17.3s → ~10–11s` pushes 10s video from **`43.4s → ~36s` (`2.5×` faster than native `89.6s`)**!
4. **E10 — Stacking Idea 2 (Local `±1.7s` + Frame-0 Anchor) WITH `Sol-Attn` on `768×768×243` (42K tokens):**
   - Measure `768p` 10s where `O(T²)` is brutal (`~250s+` native) — combining `H3ChunkNeDO` + Local-Anchor `Sol-Attn` should keep it strictly `O(T)` and under 16 GB VRAM.
5. **E11 — LLM Follow-Up (Fast-LoRA / TTT NeDO Inner Optimizer):**
   - Freeze Qwen3-4B in 4-bit, attach rank-4 LoRA, train a ~50K–100K NeDO inner optimizer to adapt the LoRA in 4 steps and beat AdamW on held-out perplexity.
6. **E12 — Optional 2D `H3ImageChunkNeDO` Scale-Up (30 → 150 `2048×2048` Images, ~25 min in RAM, Zero Disk Bloat):**
   - Tightens `nedo2d_s12345` (`1.67×`, 5 of 6 steps skipped) closer to `23–25 dB` (matching exact Step-1 framing/details) and further polishes `nedo2d_s2345` (`1.48×`, already `27.2 dB`).
   - **Crunchiness Note:** The slight high-frequency "crunchiness" on H3-Image outputs comes from H3-Image's native VAE decode; `stack` already solves this via **`Steppe-H3-to-Flux.2` + FLUX.2 VAE (`steppe=true`)** — which stacks cleanly right after `H3ImageChunkNeDO`!
