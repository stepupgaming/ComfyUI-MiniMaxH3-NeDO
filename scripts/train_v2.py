"""Fast RAM-Chunked H3ChunkNeDO v2 Trainer (22x faster on HDD datasets!).

Key optimizations:
  - Pins the permanent 16-video val set (~3.2 GB) in RAM once -> <1s val evals!
  - Loads training files from G: HDD in RAM chunks (~162 files = ~24 GB RAM, safe on 61.5 GB RAM)
    and trains 10 inner epochs per chunk (~12s/epoch on RTX 5070 Ti) across 3 outer passes
    (= 30 full epochs over all 484 videos in ~1.2 hours instead of 34 hours!).
  - Linear LR warmup + grad_accum=4 + cosine decay -> smooth, rock-solid convergence on mixed Turbo+Base12.
  - Dedicated 3D video conv + 1D audio conv with full 1.0x audio loss weight.
"""
from __future__ import annotations

import argparse
import gc
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, os.environ.get("COMFYUI_ROOT", "./ComfyUI"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "ComfyUI-MiniMaxH3-NeDO"))
from __init__ import H3ChunkNeDO  # noqa: E402


def unpack_tensor(obj, device: str) -> torch.Tensor:
    """Unpack either a raw bf16 tensor or a per-token fp8 dict {'q': fp8, 's': fp32_scale}."""
    if isinstance(obj, dict) and "q" in obj:
        return obj["q"].to(device=device, dtype=torch.bfloat16) * obj["s"].to(device=device, dtype=torch.bfloat16)
    return obj.to(device=device, dtype=torch.bfloat16)


def chunk_loss(
    pred: torch.Tensor, target: torch.Tensor, va: int, vb: int, aa: int = 0, ab: int = 0
) -> tuple[torch.Tensor, float, float, float]:
    p_v, t_v = pred[va:vb].float(), target[va:vb].float()
    t_rms = t_v.pow(2).mean().sqrt().clamp_min(1e-5)
    mse_v = F.mse_loss(p_v / t_rms, t_v / t_rms)
    cos_v = F.cosine_similarity(p_v, t_v, dim=-1).mean()

    loss_a = torch.tensor(0.0, device=pred.device)
    cos_a_val = 1.0
    if ab > aa:
        p_a, t_a = pred[aa:ab].float(), target[aa:ab].float()
        ta_rms = t_a.pow(2).mean().sqrt().clamp_min(1e-5)
        mse_a = F.mse_loss(p_a / ta_rms, t_a / ta_rms)
        cos_a = F.cosine_similarity(p_a, t_a, dim=-1).mean()
        loss_a = mse_a + 0.35 * (1.0 - cos_a)
        cos_a_val = float(cos_a.item())

    if va > 0:
        p_o, t_o = pred[:va].float(), target[:va].float()
        to_rms = t_o.pow(2).mean().sqrt().clamp_min(1e-5)
        mse_o = F.mse_loss(p_o / to_rms, t_o / to_rms)
    else:
        mse_o = torch.tensor(0.0, device=pred.device)

    loss = mse_v + 0.35 * (1.0 - cos_v) + 1.0 * loss_a + 0.25 * mse_o
    rel_l2 = float(((p_v - t_v).norm(dim=-1) / t_v.norm(dim=-1).clamp_min(1e-5)).mean().item())
    return loss, float(cos_v.item()), rel_l2, cos_a_val


@torch.no_grad()
def evaluate_val(net: H3ChunkNeDO, val_items: list[dict], device: str) -> dict[str, float]:
    net.eval()
    rels, coss, cosa = [], [], []
    t_rels, b_rels = [], []
    for item in val_items:
        recs = item["records"]
        is_turbo = len(recs) <= 5
        dh_roll = unpack_tensor(recs[0]["dh"], device)
        for s in range(1, len(recs)):
            r_prev, r_cur = recs[s - 1], recs[s]
            aa, ab = int(r_cur.get("aa", 0)), int(r_cur.get("ab", 0))
            pred = net(
                unpack_tensor(r_cur["h_in"], device),
                unpack_tensor(r_prev["h_in"], device),
                dh_roll,
                s,
                r_cur["sigma"],
                r_prev["sigma"],
                r_cur["va"],
                r_cur["vb"],
                tuple(r_cur["grid"]),
                aa=aa,
                ab=ab,
            )
            target_dh = unpack_tensor(r_cur["dh"], device)
            _, c_v, r_v, c_a = chunk_loss(pred, target_dh, r_cur["va"], r_cur["vb"], aa=aa, ab=ab)
            rels.append(r_v)
            coss.append(c_v)
            cosa.append(c_a)
            if is_turbo:
                t_rels.append(r_v)
            else:
                b_rels.append(r_v)
            # For Base12, refresh every 4 steps (matching base_h3_stride mode!)
            dh_roll = target_dh if ((not is_turbo) and (s % 4 == 0)) else pred
    return {
        "rel_l2": sum(rels) / max(len(rels), 1),
        "v_cos": sum(coss) / max(len(coss), 1),
        "a_cos": sum(cosa) / max(len(cosa), 1),
        "turbo_rel": sum(t_rels) / max(len(t_rels), 1),
        "base_rel": sum(b_rels) / max(len(b_rels), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Fast RAM-Chunked H3ChunkNeDO v2 Trainer")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--val-dir", type=Path, required=True)
    ap.add_argument("--out-ckpt", type=Path, required=True)
    ap.add_argument("--resume-ckpt", type=Path, default=None)
    ap.add_argument("--bottleneck", type=int, default=384)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--outer-passes", type=int, default=3, help="Full passes over all chunks (default 3)")
    ap.add_argument("--inner-epochs", type=int, default=10, help="In-RAM epochs per chunk (default 10 -> 30 total equiv epochs)")
    ap.add_argument("--chunk-size", type=int, default=162, help="Files per RAM chunk (~24 GB RAM)")
    ap.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps")
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()

    train_files = sorted(args.data_dir.glob("*.pt"))
    val_files = sorted(args.val_dir.glob("*.pt"))
    assert len(train_files) > 0 and len(val_files) > 0

    device = "cuda"
    cfg = dict(hidden_dim=5376, bottleneck=args.bottleneck, depth=args.depth, v2_sigma=True, use_audio_conv=True)
    net = H3ChunkNeDO(**cfg).to(device=device, dtype=torch.bfloat16)

    best_rel = 999.0
    if args.resume_ckpt is not None and args.resume_ckpt.exists():
        ck = torch.load(args.resume_ckpt, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["state_dict"])
        best_rel = float(ck.get("val_rel_l2", 999.0))
        print(f"[TrainV2] Resumed from {args.resume_ckpt} (prev best rel_l2={best_rel:.4f})", flush=True)

    n_params = sum(p.numel() for p in net.parameters())
    print(
        f"[TrainV2] H3ChunkNeDO v2: {n_params:,} params ({n_params*2/1e6:.2f} MB bf16) | "
        f"{len(train_files)} train / {len(val_files)} val | "
        f"{args.outer_passes} outer x {args.inner_epochs} inner epochs | chunk={args.chunk_size} | accum={args.grad_accum} | lr={args.lr}",
        flush=True,
    )

    # Pin permanent val set (~3.2 GB) in RAM once!
    t_val0 = time.perf_counter()
    val_items = [torch.load(fp, map_location="cpu", weights_only=False) for fp in val_files]
    print(f"[TrainV2] Pinned {len(val_items)} val videos in RAM ({time.perf_counter()-t_val0:.1f}s)", flush=True)

    m0 = evaluate_val(net, val_items, device)
    print(
        f"  [Init Ep00] val v_cos={m0['v_cos']:.4f} a_cos={m0['a_cos']:.4f} rel_l2={m0['rel_l2']:.4f} "
        f"(turbo={m0['turbo_rel']:.4f}, base={m0['base_rel']:.4f})",
        flush=True,
    )

    total_opt_steps = max(1, (args.outer_passes * args.inner_epochs * len(train_files)) // args.grad_accum)
    warmup_steps = min(150, max(20, total_opt_steps // 20))
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-3)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    t0 = time.perf_counter()
    global_opt_step = 0

    for op in range(1, args.outer_passes + 1):
        shuffled_files = list(train_files)
        random.Random(1000 + op).shuffle(shuffled_files)
        chunks = [shuffled_files[i : i + args.chunk_size] for i in range(0, len(shuffled_files), args.chunk_size)]

        for ci, cfiles in enumerate(chunks, 1):
            tc0 = time.perf_counter()
            chunk_items = [torch.load(fp, map_location="cpu", weights_only=False) for fp in cfiles]
            print(f"[Pass {op}/{args.outer_passes} | Chunk {ci}/{len(chunks)}] Loaded {len(chunk_items)} vids into RAM ({time.perf_counter()-tc0:.1f}s)", flush=True)

            for ie in range(1, args.inner_epochs + 1):
                net.train()
                random.shuffle(chunk_items)
                opt.zero_grad(set_to_none=True)
                accum_cnt = 0

                for item in chunk_items:
                    recs = item["records"]
                    dh_roll = unpack_tensor(recs[0]["dh"], device)
                    n_tr = len(recs) - 1
                    for s in range(1, len(recs)):
                        r_prev, r_cur = recs[s - 1], recs[s]
                        use_roll = (op > 1 or ie > 2) and (s % 4 != 0)
                        inp_dh = dh_roll if use_roll else unpack_tensor(r_prev["dh"], device)
                        aa, ab = int(r_cur.get("aa", 0)), int(r_cur.get("ab", 0))
                        pred = net(
                            unpack_tensor(r_cur["h_in"], device),
                            unpack_tensor(r_prev["h_in"], device),
                            inp_dh,
                            s,
                            r_cur["sigma"],
                            r_prev["sigma"],
                            r_cur["va"],
                            r_cur["vb"],
                            tuple(r_cur["grid"]),
                            aa=aa,
                            ab=ab,
                        )
                        w_s = 1.5 if s == 1 else 1.0
                        target_dh = unpack_tensor(r_cur["dh"], device)
                        l_s, _, _, _ = chunk_loss(pred, target_dh, r_cur["va"], r_cur["vb"], aa=aa, ab=ab)
                        (w_s * l_s / (max(n_tr, 1) * args.grad_accum)).backward()
                        dh_roll = pred.detach()

                    accum_cnt += 1
                    if accum_cnt >= args.grad_accum:
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                        opt.step()
                        sched.step()
                        opt.zero_grad(set_to_none=True)
                        accum_cnt = 0
                        global_opt_step += 1

                if accum_cnt > 0:
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                    global_opt_step += 1

                if ie in (1, 5, args.inner_epochs):
                    m = evaluate_val(net, val_items, device)
                    lr_now = opt.param_groups[0]["lr"]
                    tag = ""
                    if m["rel_l2"] < best_rel:
                        best_rel = m["rel_l2"]
                        args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
                        torch.save(
                            {
                                "state_dict": net.state_dict(),
                                "config": cfg,
                                "val_rel_l2": m["rel_l2"],
                                "val_cos": m["v_cos"],
                                "val_a_cos": m["a_cos"],
                                "val_turbo_rel": m["turbo_rel"],
                                "val_base_rel": m["base_rel"],
                                "chunk": [2, 28],
                            },
                            args.out_ckpt,
                        )
                        tag = " *BEST*"
                    print(
                        f"  [P{op} C{ci} E{ie:02d}] val v_cos={m['v_cos']:.4f} a_cos={m['a_cos']:.4f} "
                        f"rel_l2={m['rel_l2']:.4f} (turbo={m['turbo_rel']:.4f}, base={m['base_rel']:.4f}) "
                        f"lr={lr_now:.1e} ({time.perf_counter()-t0:.0f}s){tag}",
                        flush=True,
                    )

            del chunk_items
            gc.collect()

    print(f"[TrainV2] DONE -> {args.out_ckpt} (best val_rel_l2={best_rel:.4f}, total {(time.perf_counter()-t0)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
