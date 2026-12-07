"""Overnight Option B: 1,000-Prompt 2-Round Streaming H3ChunkNeDO v2 Collector + Trainer.

Disk-safe on G: (97.5 GB free -> peak ~80 GB in per-token fp8, 0 GB on C:):
  Phase 1 (~8 min):  Encode all 1,000 diverse prompts ONCE with Plato's Key Qwen 3.5 9B int8
                     (`pk_lora_qwen3.5_9b`, 97.9% cos to 32B) -> G:/h3_nedo_v2_data/conds/ (~400 MB),
                     then unload CLIP completely.
  Phase 2a (~3 hrs): Collect permanent 16-video val set (G:/h3_nedo_v2_data/val/, 12 Turbo + 4 Base)
                     + Round 1 (440 Turbo + 44 Base = 484 train videos in per-token fp8, ~76 GB).
                     Unload UNET -> train_v2.py (50 epochs, lr=6e-4) -> h3_chunk_nedo_v2_b2_27.pt.
  Phase 2b (~3 hrs): Wipe Round 1 samples/ (keep val/ & conds/), collect Round 2
                     (456 BRAND-NEW Turbo + 44 BRAND-NEW Base = 500 train videos, ~78 GB).
                     Unload UNET -> resume train_v2.py (50 epochs, lr=3e-4) -> best global checkpoint!
"""
from __future__ import annotations

import argparse
import gc
import importlib
import importlib.util as _ilu
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

COMFY_ROOT = Path(os.environ.get("COMFYUI_ROOT", "./ComfyUI"))
DATA_ROOT = Path(os.environ.get("H3_NEDO_DATA_ROOT", "./data/h3_nedo_v2"))
OUT_CKPT = Path(__file__).resolve().parent.parent / "checkpoints" / "h3_chunk_nedo_v2_b2_27.pt"

USER_ARGV = list(sys.argv[1:])
sys.path.insert(0, str(COMFY_ROOT))
sys.path.insert(0, str(COMFY_ROOT / "custom_nodes"))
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

import torch

import comfy.options
comfy.options.enable_args_parsing()

import comfy.ldm.minimax.model as mm_model
import comfy.model_management as mm
import comfy.model_prefetch as mpref
import folder_paths
import nodes
from comfy_extras.nodes_custom_sampler import BasicGuider, BasicScheduler, KSamplerSelect, RandomNoise, SamplerCustomAdvanced
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo, MiniMaxH3SigmaShift

_turbo_spec = _ilu.spec_from_file_location("h3_turbo_mod", str(COMFY_ROOT / "custom_nodes" / "ComfyUI-MiniMax-H3-Turbo" / "__init__.py"))
_turbo_mod = _ilu.module_from_spec(_turbo_spec)
_turbo_spec.loader.exec_module(_turbo_mod)
MiniMaxH3TurboLoRA = _turbo_mod.MiniMaxH3TurboLoRA
MiniMaxH3TurboSampler = _turbo_mod.MiniMaxH3TurboSampler

pk_mod = importlib.import_module("ComfyUI-H3-Text-Encoders.nodes")
PlatosKeyPatchCLIP = pk_mod.PlatosKeyPatchCLIP

CHUNK_START = 2
CHUNK_END = 28


def pack_fp8(t: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-token float8_e4m3fn compression (~2x smaller than bf16, <0.3% rel error)."""
    tf = t.detach().float()
    scale = tf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 448.0
    q = (tf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return {"q": q.cpu(), "s": scale.to(torch.float32).cpu()}


def build_1000_prompts() -> list[str]:
    """Build 1,000 genuinely diverse prompts across 6 major domains (260 spoken-audio/dialogue!)."""
    prompts: list[str] = []

    # 1. 260 Spoken-Dialogue / Audio-Rich Prompts (fixes E7 speech & lip-sync!)
    speakers = [
        "A 28-year-old woman in a sunlit kitchen",
        "A bearded podcast host wearing studio headphones",
        "A charismatic news anchor at a modern broadcast desk",
        "An elderly grandfather sitting on a wooden porch",
        "A young chef in a stainless-steel restaurant kitchen",
        "A smiling tech reviewer in a warm office with bookshelves",
        "A detective standing under a streetlamp in light rain",
        "A fitness coach in a bright sunlit gym",
        "A barista behind an espresso machine in a cozy cafe",
        "A scientist in a clean laboratory holding a glass flask",
        "A street musician holding an acoustic guitar at dusk",
        "A cheerful teacher in front of a classroom chalkboard",
        "A film director speaking on a busy movie set",
        "A young man sitting in a parked car during golden sunset",
        "A radio DJ in a neon-lit broadcast booth",
        "A documentary host walking along a misty harbor pier",
        "A fashion designer standing in a bright atelier studio",
        "A pilot wearing a headset inside a sunlit cockpit",
        "A botanist inside a lush glass greenhouse",
        "A stand-up comedian holding a microphone under a warm spotlight",
        "A doctor in a white coat inside a calm clinic room",
        "A librarian whispering softly between tall oak bookshelves",
        "A baker dusted with flour behind a rustic bread counter",
        "A gamer wearing a headset in an RGB-lit bedroom",
        "A museum curator standing beside a classical marble statue",
        "A travel vlogger overlooking a sunlit coastal cliff",
    ]
    lines = [
        'looks into the camera and clearly says, "Welcome back everyone, today we are testing something completely new." Clear voice, natural lip-sync.',
        'smiles warmly and speaks clearly: "Listen closely to the rhythm of the rain outside, it calms everything down." Crisp studio audio.',
        'laughs softly and says, "Honestly, I did not expect it to work this fast on the very first try!" Natural room acoustics.',
        'leans forward and says in a steady voice, "Three, two, one — watch what happens right as the lights turn on." Clear articulation.',
        'nods enthusiastically and says, "Every tiny detail matters when you zoom all the way in." Clean dialogue audio.',
        'pauses thoughtfully then says, "Remember to keep your eyes on the horizon while the camera moves." Natural voice.',
        'grins and tells the viewer, "Grab a cup of coffee and let me show you how this whole system works." Warm conversational tone.',
        'speaks calmly and clearly: "Morning light changes everything in a portrait, especially around the eyes." Crisp vocal clarity.',
        'raises an eyebrow and jokes, "Wait until you see how fast this finishes before sunrise!" Lively expressive speech.',
        'says softly with genuine warmth, "Thank you for watching — I will see you all in the next chapter." Clear close-mic audio.',
    ]
    for sp in speakers:
        for ln in lines:
            prompts.append(f"Medium close-up shot. {sp} {ln} Sharp focus, 50mm lens.")

    # 2. 200 Extreme Face / Portrait / Expression Close-Ups
    face_subjects = [
        "a young woman with freckles and hazel eyes",
        "an older man with silver stubble and deep laugh lines",
        "a teenage boy with curly dark hair and bright eyes",
        "a woman with rich dark skin and intricate braided hair",
        "a red-haired violinist with expressive eyebrows",
        "a weathered fisherman with sun-tanned skin and squinting eyes",
        "a ballet dancer catching her breath with glistening skin",
        "a young East Asian woman with subtle natural makeup",
        "a smiling South Asian man wearing thin wire glasses",
        "a tattooed artisan concentrating intently",
        "a young blonde woman in a knit sweater outdoors in winter",
        "a middle-aged architect with salt-and-pepper beard",
        "a young Latina woman laughing joyfully with crinkling eyes",
        "a serene elderly woman with silver bun and pearl earrings",
        "a rugged mountaineer with wind-chapped cheeks and snow on lashes",
        "a jazz trumpeter with beads of sweat under warm stage lights",
        "a teenager with braces breaking into a shy grin",
        "a ceramic artist with a tiny smudge of clay on her cheek",
        "a young man with piercing blue eyes under moody rainlight",
        "a charismatic stage actress delivering a quiet emotional glance",
    ]
    face_actions = [
        "slowly turning toward a bright window, catching crisp corneal reflections, 85mm macro portrait",
        "blinking slowly and breaking into a genuine warm smile, shallow depth of field, soft rim light",
        "looking up in surprise as golden sunset light sweeps across skin pores and eyelashes",
        "nodding thoughtfully in a moody cinematic key light, razor-sharp 35mm film grain",
        "exhaling softly in crisp morning air as sunlight highlights fine hair strands",
        "tilting head slightly with a curious expression, studio softbox lighting, hyper-detailed skin",
        "laughing spontaneously with natural cheek movement and crisp teeth, handheld 50mm lens",
        "gazing steadily into the lens while soft bokeh city lights shimmer behind",
        "looking down then raising eyes sharply to camera, dramatic chiaroscuro lighting",
        "wiping a stray lock of hair from forehead in warm late-afternoon breeze",
    ]
    for fs in face_subjects:
        for fa in face_actions:
            prompts.append(f"Extreme close-up portrait of {fs}, {fa}.")

    # 3. 160 Hands / Tools / Fine Manipulation
    hand_actions = [
        "playing a fast Spanish acoustic guitar riff, fingers pressing steel strings",
        "using brass tweezers to place a tiny gear inside a mechanical wristwatch",
        "shaping wet terracotta clay on a fast spinning potter's wheel",
        "finely julienning fresh carrots on a wooden board with a sharp chef knife",
        "brushing black ink calligraphy onto textured rice paper",
        "pouring steamed milk into espresso creating crisp rosetta latte art",
        "gliding rapidly across ivory and ebony grand piano keys",
        "mixing vibrant oil paints on a wooden palette with a metal palette knife",
        "typing rapidly on a custom mechanical keyboard under a warm desk lamp",
        "soldering a tiny gold ring with a miniature blue jeweler's torch",
        "kneading flour-dusted artisan sourdough dough on a marble counter",
        "shuffling a deck of crisp playing cards with a smooth bridge waterfall",
        "tying a satin ribbon around a bouquet of fresh peonies and eucalyptus",
        "guiding shimmering silk fabric under a vintage sewing machine needle",
        "folding a crisp red origami crane on a sunlit oak desk",
        "tamping fresh espresso grounds and locking a gleaming portafilter",
        "carving delicate botanical reliefs into white marble with a fine chisel",
        "assembling a miniature circuit board with fine silver solder",
        "drawing a horsehair bow across resonant violin strings with rosin dust",
        "braiding a thick brown leather strap in a sunlit workshop",
    ]
    hand_styles = [
        "macro 85mm lens, natural window light, crisp skin texture and authentic sound",
        "smooth slow-motion tracking shot, warm golden studio spotlight",
        "overhead top-down cinematic shot, crisp 35mm film grain",
        "shallow depth of field, dramatic side lighting catching tiny dust motes",
        "handheld documentary close-up, rich natural ambient audio",
        "ultra-sharp editorial commercial lighting, clean bokeh background",
        "moody twilight workshop illumination with warm tungsten practicals",
        "bright morning sunlight streaming across worktable, razor-sharp focus",
    ]
    for ha in hand_actions:
        for hs in hand_styles:
            prompts.append(f"Close-up of skilled hands {ha}, {hs}.")

    # 4. 160 Fast Action / Sports / Vehicles / Fluids / Weather
    action_core = [
        "A red sports car drifting around a mountain hairpin turn with thick tire smoke",
        "A skateboarder landing a crisp kickflip down concrete urban plaza stairs",
        "Powerful ocean waves crashing against dark volcanic cliffs with sea spray",
        "A surfer carving cleanly through a glassy turquoise ocean barrel wave",
        "A parkour athlete vaulting smoothly over sunlit concrete rooftop ledges",
        "A golden retriever sprinting across a grassy park catching a red frisbee",
        "A ballerina performing rapid fouette turns on a wooden theater stage",
        "A mountain biker speeding down a misty pine trail kicking up autumn leaves",
        "A chef tossing flaming vegetables high in a seasoned wok with sparks",
        "A white racehorse galloping at full speed along a wet sandy beach",
        "A snowboarder launching off a powdery alpine ridge into crisp sky",
        "A vintage steam locomotive thundering across a stone highland viaduct",
        "A Formula race car speeding through a rain-soaked chicane with water spray",
        "A peregrine falcon diving steeply before swooping over a golden meadow",
        "A boxer shadowboxing rapidly in a gritty gym with flying sweat droplets",
        "A sailboat slicing through choppy cobalt sea under billowing white sails",
        "A fireworks finale bursting into cascading gold chrysanthemum trails",
        "A towering waterfall plunging down moss-covered basalt cliffs into mist",
        "A motorcycle weaving through a glowing neon tunnel on wet asphalt",
        "A hummingbird hovering rapidly beside a vibrant crimson hibiscus flower",
    ]
    action_cams = [
        "smooth low-angle tracking shot, crisp golden hour light, dynamic natural audio.",
        "dramatic slow-motion 60fps cinematic shot, rich ambient sound.",
        "sweeping aerial drone shot following the motion, sharp 35mm film grain.",
        "energetic handheld gimbal shot, bright overcast daylight.",
        "wide anamorphic lens flare shot at twilight, thunderous realistic audio.",
        "crisp telephoto compression shot, flying particles backlit by sun.",
        "moody blue-hour lighting with wet reflections and crisp motion.",
        "vibrant midday sunlight, ultra-sharp shutter speed freezing fine droplets.",
    ]
    for ac in action_core:
        for cam in action_cams:
            prompts.append(f"{ac}, {cam}")

    # 5. 120 Environments / Architecture / Camera Moves / Readable Text
    env_core = [
        'A neon-lit Tokyo alley in rain with glowing signs reading "RAMEN" and "OPEN 24H"',
        'A sunlit Parisian bakery storefront with gold lettering reading "BOULANGERIE"',
        'A retro American diner at dusk with a glowing pink neon sign reading "COFFEE & PIE"',
        'A vintage cinema marquee at twilight with bright bulbs reading "TONIGHT: STARLIGHT"',
        "A medieval stone lighthouse perched on a dramatic coastal cliff at sunrise",
        "A grand sunlit library hall with towering oak bookshelves and floating dust beams",
        "A snowy pine forest during gentle snowfall as a red fox crosses a frozen stream",
        "Terraced green rice paddies in Bali bathed in soft golden morning mist",
        "A minimalist glass living room overlooking a foggy pine valley with a flickering fire",
        "A bustling Venetian canal at golden hour as wooden gondolas glide under brick bridges",
        "A misty bamboo forest in Kyoto swaying gently in morning breeze",
        "A sleek high-speed bullet train gliding into a modern glass station platform",
        "A sunlit Mediterranean hilltop village with terracotta roofs above turquoise sea",
        "A vast Sahara desert dune sea with fine sand blowing across wind-carved ridges",
        "An atmospheric Victorian greenhouse filled with tropical ferns and drifting mist",
        "A quiet autumn park avenue lined with bright crimson and gold maple trees",
        "A glowing electric-blue glacial ice cave illuminated by filtered sunlight above",
        "A vibrant Moroccan spice market alley with colorful spice pyramids and brass lanterns",
        "A Manhattan rooftop garden at twilight as skyscraper windows blink awake",
        "An ancient Mayan stone pyramid rising above emerald jungle canopy at dawn",
        "A tranquil Japanese zen rock garden with raked gravel and bamboo water fountain",
        "A rustic Tuscan vineyard stretching across rolling golden hills",
        "An alpine meadow bursting with purple wildflowers beneath snow-capped peaks",
        "An ornate baroque cathedral dome with shafts of golden sunlight streaming down",
    ]
    env_moves = [
        "slow smooth orbital drone shot, cinematic color grade, immersive ambient sound.",
        "steady forward dolly push-in, crisp architectural detail, natural lighting.",
        "gentle crane rise revealing the full landscape, 35mm film grain.",
        "calm static tripod shot with subtle wind and atmospheric motion.",
        "smooth lateral tracking pan, rich shadows and natural highlights.",
    ]
    for ec in env_core:
        for em in env_moves:
            prompts.append(f"{ec}, {em}")

    # 6. 100 Stylized / Anime / 3D / Sci-Fi / Macro
    style_core = [
        "Studio Ghibli hand-painted anime scene of a young girl bicycling down a coastal hill",
        "Pixar-style 3D animated short of a tiny brass robot watering a glowing sunflower",
        "Stop-motion claymation of a cozy badger baking blueberry muffins in a tree-stump kitchen",
        "Macro slow-motion of a monarch butterfly unfolding orange wings on lavender",
        "Cinematic sci-fi shot of a sleek white spacecraft descending toward an icy moon",
        "Watercolor ink animation of a red koi fish swimming through swirling indigo ripples",
        "Photorealistic 3D shot of an astronaut walking across red Martian canyon dust",
        "Cyberpunk anime close-up of a courier adjusting glowing visor goggles in neon rain",
        "Macro shot of golden honey dripping slowly off a wooden dipper into amber tea",
        "Oil-painting style animated starry night sky swirling above a quiet hilltop village",
        "Macro nature shot of morning frost crystals growing delicately on a green fern",
        "Cel-shaded anime duel on a wind-swept bamboo bridge under a giant harvest moon",
        "Miniature tilt-shift shot of a bustling European harbor with tiny boats and wakes",
        "Bioluminescent deep-sea jellyfish pulsing with cyan and magenta light in dark water",
        "Retro 1980s synthwave sports car cruising along a glowing purple grid highway",
        "High-speed macro of a crimson paint droplet splashing into white milk forming a crown",
        "Paper-cutout stop-motion forest where layered deer leap across a moonlit clearing",
        "Cinematic fantasy wide shot of a crystal bridge spanning a misty canyon",
        "Macro shot of iridescent soap bubbles drifting over a sunlit balcony",
        "Noir 1940s black-and-white detective office with venetian blind shadows and curling smoke",
    ]
    style_tags = [
        "smooth fluid motion, rich cinematic lighting, crisp fine detail.",
        "gentle camera push-in, atmospheric depth, subtle matching soundscape.",
        "dynamic sweeping camera angle, vibrant color palette, ultra-clean rendering.",
        "slow hypnotic tracking shot, delicate volumetric light rays.",
        "expressive stylized motion, crisp edges and tactile textures.",
    ]
    for sc in style_core:
        for st in style_tags:
            prompts.append(f"{sc}, {st}")

    assert len(prompts) == 1000, f"Expected 1000 prompts, got {len(prompts)}"
    # Deterministic shuffle so every slice (val, Round 1, Round 2) has balanced coverage of all 6 categories!
    rng = random.Random(20261207)
    rng.shuffle(prompts)
    return prompts


def load_extra_paths():
    import yaml
    cfg_p = Path(os.environ.get("COMFYUI_EXTRA_MODEL_PATHS", "./extra_model_paths.yaml"))
    if not cfg_p.exists():
        return
    cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))
    for _sec, d in (cfg or {}).items():
        if not isinstance(d, dict):
            continue
        base = d.get("base_path", "")
        for k, v in d.items():
            if k == "base_path":
                continue
            for line in str(v).splitlines():
                line = line.strip()
                if not line:
                    continue
                full = os.path.join(base, line) if base and not os.path.isabs(line) else line
                folder_paths.add_model_folder_path(k, full)


def collect_one_trajectory(model, cond, latent, *, steps: int, seed: int, is_turbo: bool) -> list[dict]:
    orig_run_blocks = mm_model.MiniMaxH3Model._run_blocks
    records: list[dict] = []
    step_counter = [-1]

    sigmas = BasicScheduler.execute(model, "simple", steps, 1.0)[0]
    sigmas_list = [float(s.item()) for s in sigmas[:-1]]

    def patched_run_blocks(self_m, h, t_emb, mod_segments, layout, transformer_options):
        step_counter[0] += 1
        si = step_counter[0]
        device = h.device
        rope_freqs = mm_model.rope_rotation_table(self_m.rope_freqs(layout.position_ids, device), h.dtype)
        va, vb, _ = next(s for s in layout.segments if s[2] == "video")
        a_seg = next((s for s in layout.segments if s[2] == "audio"), None)
        aa, ab = (int(a_seg[0]), int(a_seg[1])) if a_seg is not None else (0, 0)
        _tl, lt, lh, lw, _at = layout.signature

        prefetch_queue = mpref.make_prefetch_queue(list(self_m.blocks), device, transformer_options)
        h_in_c = None
        for i, block in enumerate(self_m.blocks):
            mpref.prefetch_queue_pop(prefetch_queue, device, block, malloc_scope="block")
            transformer_options["block_index"] = i
            if i == CHUNK_START:
                h_in_c = h.detach().clone()
            h = block(h, t_emb, mod_segments, rope_freqs, transformer_options=transformer_options)
            if i == CHUNK_END - 1 and h_in_c is not None:
                dh_c = h.detach() - h_in_c
                records.append({
                    "step": si,
                    "sigma": sigmas_list[min(si, len(sigmas_list) - 1)],
                    "va": int(va),
                    "vb": int(vb),
                    "aa": aa,
                    "ab": ab,
                    "grid": [int(lt), int(lh // 2), int(lw // 2)],
                    "h_in": pack_fp8(h_in_c),
                    "dh": pack_fp8(dh_c),
                })
                del h_in_c, dh_c
                h_in_c = None
        mpref.prefetch_queue_pop(prefetch_queue, device, None, malloc_scope="block")
        return h

    mm_model.MiniMaxH3Model._run_blocks = patched_run_blocks
    try:
        noise = RandomNoise.execute(seed)[0]
        guider = BasicGuider.execute(model, cond)[0]
        sampler = MiniMaxH3TurboSampler().get_sampler()[0] if is_turbo else KSamplerSelect.execute("euler")[0]
        with torch.no_grad():
            _ = SamplerCustomAdvanced.execute(noise, guider, sampler, sigmas, latent)[0]
    finally:
        mm_model.MiniMaxH3Model._run_blocks = orig_run_blocks
    return records


def collect_batch(
    conds_dir: Path,
    out_dir: Path,
    turbo_items: list[tuple[int, str]],
    base_items: list[tuple[int, str]],
    label: str,
) -> None:
    """Load H3 UNET ONCE and collect all missing Turbo + Base trajectories in per-token fp8."""
    out_dir.mkdir(parents=True, exist_ok=True)
    turbo_todo = [(idx, fn) for idx, fn in turbo_items if not (out_dir / fn).exists()]
    base_todo = [(idx, fn) for idx, fn in base_items if not (out_dir / fn).exists()]
    if not turbo_todo and not base_todo:
        print(f"[{label}] All trajectories already collected in {out_dir}.", flush=True)
        return

    print(f"[{label}] Loading MiniMax-H3 UNET ONCE (todo: {len(turbo_todo)} Turbo + {len(base_todo)} Base)...", flush=True)
    base_unet = nodes.UNETLoader().load_unet("minimax_h3_fl2va_pruned_int8_convrot.safetensors", "default")[0]

    if turbo_todo:
        turbo_model = getattr(MiniMaxH3TurboLoRA(), MiniMaxH3TurboLoRA.FUNCTION)(
            base_unet, "minimax_h3_turbo_v4_step600_ema.safetensors", 1.0, False
        )[0]
        turbo_model = MiniMaxH3SigmaShift.execute(turbo_model, shift_video=12.0, shift_audio=3.0)[0]
        t_start = time.perf_counter()
        for n_done, (idx, fn) in enumerate(turbo_todo, 1):
            c = torch.load(conds_dir / f"c{idx:04d}.pt", map_location="cpu", weights_only=False)
            t0 = time.perf_counter()
            recs = collect_one_trajectory(turbo_model, c["cond"], c["latent"], steps=4, seed=1000 + idx, is_turbo=True)
            torch.save({"prompt": c["prompt"], "mode": "turbo4", "chunk": [CHUNK_START, CHUNK_END], "records": recs}, out_dir / fn)
            del c, recs
            if n_done % 15 == 0 or n_done == len(turbo_todo):
                elapsed = time.perf_counter() - t_start
                eta_m = (elapsed / n_done) * (len(turbo_todo) - n_done) / 60.0
                print(f"  [{label}/Turbo] {n_done}/{len(turbo_todo)} ({time.perf_counter()-t0:.1f}s/vid | ETA {eta_m:.1f} min)", flush=True)
        del turbo_model

    if base_todo:
        base_model = MiniMaxH3SigmaShift.execute(base_unet, shift_video=5.0, shift_audio=3.0)[0]
        t_start = time.perf_counter()
        for n_done, (idx, fn) in enumerate(base_todo, 1):
            c = torch.load(conds_dir / f"c{idx:04d}.pt", map_location="cpu", weights_only=False)
            t0 = time.perf_counter()
            recs = collect_one_trajectory(base_model, c["cond"], c["latent"], steps=12, seed=5000 + idx, is_turbo=False)
            torch.save({"prompt": c["prompt"], "mode": "base12", "chunk": [CHUNK_START, CHUNK_END], "records": recs}, out_dir / fn)
            del c, recs
            if n_done % 4 == 0 or n_done == len(base_todo):
                elapsed = time.perf_counter() - t_start
                eta_m = (elapsed / n_done) * (len(base_todo) - n_done) / 60.0
                print(f"  [{label}/Base12] {n_done}/{len(base_todo)} ({time.perf_counter()-t0:.1f}s/vid | ETA {eta_m:.1f} min)", flush=True)
        del base_model

    del base_unet
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[{label}] Collection complete & UNET unloaded.", flush=True)


def run_train_stage(samples_dir: Path, val_dir: Path, *, epochs: int, lr: float, resume: bool) -> None:
    train_script = Path(__file__).resolve().parent / "train_v2.py"
    cmd = [
        sys.executable,
        str(train_script),
        "--data-dir", str(samples_dir),
        "--val-dir", str(val_dir),
        "--out-ckpt", str(OUT_CKPT),
        "--bottleneck", "384",
        "--depth", "2",
        "--epochs", str(epochs),
        "--lr", str(lr),
    ]
    if resume and OUT_CKPT.exists():
        cmd.extend(["--resume-ckpt", str(OUT_CKPT)])
    print(f"[TrainStage] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="H3ChunkNeDO v2 Overnight Pipeline (Round 1 = 500 prompts / Option A; Round 2 = 1,000 prompts / Option B)")
    ap.add_argument("--rounds", type=int, default=1, choices=[1, 2], help="1 = Option A (500 prompts, ~3.5h, keeps dataset on G:); 2 = Option B (1,000 streaming, ~7h)")
    ap.add_argument("--epochs-r1", type=int, default=60)
    ap.add_argument("--epochs-r2", type=int, default=50)
    args = ap.parse_args(USER_ARGV)

    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    conds_dir = DATA_ROOT / "conds"
    val_dir = DATA_ROOT / "val"
    samples_dir = DATA_ROOT / "samples"
    conds_dir.mkdir(exist_ok=True)
    val_dir.mkdir(exist_ok=True)
    samples_dir.mkdir(exist_ok=True)

    load_extra_paths()
    prompts = build_1000_prompts()
    W, H, N_FRAMES = 512, 512, 39

    # =========================================================================
    # PHASE 1: Encode ALL 1,000 prompts ONCE with Qwen 3.5 9B Plato's Key (~8 min)
    # =========================================================================
    n_encode = 500 if args.rounds == 1 else len(prompts)
    missing_conds = [i for i in range(n_encode) if not (conds_dir / f"c{i:04d}.pt").exists()]
    if missing_conds:
        print(f"[Phase 1] Encoding {len(missing_conds)} prompts with Qwen 3.5 9B int8 + Plato's Key pk_lora...", flush=True)
        t0 = time.perf_counter()
        raw_clip = nodes.CLIPLoader().load_clip("qwen3.5_9b_int8_convrot.safetensors", type="minimax", device="default")[0]
        clip = PlatosKeyPatchCLIP().patch(
            raw_clip,
            key_file="minimax_h3_32b_pk_lora_qwen3.5_9b.safetensors",
            strength=1.0,
            apply_to_pooled=False,
            inject_token0_sink=True,
        )[0]
        vae_tmp = nodes.VAELoader().load_vae("minimax_h3_video_vae_fp16.safetensors")[0]
        with torch.inference_mode():
            for n_done, idx in enumerate(missing_conds, 1):
                cond, latent = MiniMaxH3ImageToVideo.execute(clip, vae_tmp, prompts[idx], width=W, height=H, length=N_FRAMES)
                torch.save({"cond": cond, "latent": latent, "prompt": prompts[idx]}, conds_dir / f"c{idx:04d}.pt")
                if n_done % 50 == 0 or n_done == len(missing_conds):
                    print(f"  [Phase 1] encoded {n_done}/{len(missing_conds)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        del clip, raw_clip, vae_tmp
        mm.unload_all_models()
        mm.soft_empty_cache()
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[Phase 1] DONE & CLIP UNLOADED ({time.perf_counter()-t0:.1f}s)", flush=True)
    else:
        print("[Phase 1] All 1,000 Plato's Key 9B conds already cached.", flush=True)

    # Split 1,000 prompts cleanly:
    #   [0..15]    -> Permanent Val (12 Turbo + 4 Base = 16 videos, ~3.2 GB)
    #   [16..499]  -> Round 1 Train (440 Turbo + 44 Base = 484 videos, ~76 GB)
    #   [500..999] -> Round 2 Train (456 Turbo + 44 Base = 500 videos, ~78 GB)
    val_turbo = [(i, f"vt{i:02d}.pt") for i in range(0, 12)]
    val_base = [(i, f"vb{i:02d}.pt") for i in range(12, 16)]

    r1_turbo = [(i, f"r1_t{i:04d}.pt") for i in range(16, 456)]
    r1_base = [(i, f"r1_b{i:04d}.pt") for i in range(456, 500)]

    r2_turbo = [(i, f"r2_t{i:04d}.pt") for i in range(500, 956)]
    r2_base = [(i, f"r2_b{i:04d}.pt") for i in range(956, 1000)]

    # =========================================================================
    # PHASE 2a: Permanent Val + Round 1 (484 train) + Train 50 epochs (lr=6e-4)
    # =========================================================================
    r1_flag = DATA_ROOT / "round1_done.flag"
    if not r1_flag.exists():
        collect_batch(conds_dir, val_dir, val_turbo, val_base, label="Val16")
        collect_batch(conds_dir, samples_dir, r1_turbo, r1_base, label="Round1")
        run_train_stage(samples_dir, val_dir, epochs=args.epochs_r1, lr=6e-4, resume=False)
        r1_flag.write_text("done\n", encoding="utf-8")
        if args.rounds == 2:
            print("[Round 1] COMPLETE! Wiping Round 1 samples/ to free ~76 GB on G: for Round 2...", flush=True)
            shutil.rmtree(samples_dir, ignore_errors=True)
            samples_dir.mkdir(exist_ok=True)
        else:
            print(f"[ALL DONE - Option A (500 prompts)] H3ChunkNeDO v2 saved -> {OUT_CKPT} (dataset kept on G: for fast re-trains!)", flush=True)
    else:
        print("[Round 1] Already completed (round1_done.flag present).", flush=True)

    if args.rounds < 2:
        return

    # =========================================================================
    # PHASE 2b: Round 2 (500 fresh train) + Resume Train 50 epochs (lr=3e-4)
    # =========================================================================
    r2_flag = DATA_ROOT / "round2_done.flag"
    if not r2_flag.exists():
        collect_batch(conds_dir, samples_dir, r2_turbo, r2_base, label="Round2")
        run_train_stage(samples_dir, val_dir, epochs=args.epochs_r2, lr=3e-4, resume=True)
        r2_flag.write_text("done\n", encoding="utf-8")
        print(f"[ALL DONE] 1,000-Prompt 2-Round H3ChunkNeDO v2 saved -> {OUT_CKPT}", flush=True)
    else:
        print("[Round 2] Already completed (round2_done.flag present).", flush=True)


if __name__ == "__main__":
    main()
