#!/usr/bin/env python3
"""Controlled Baseline 1b (`B` Single-Pass) & `B <-> B` Self-Recursion for Frozen DINOv3-SAT.

Supports:
  - `--num_rounds 1` (`B` only): Frozen DINOv3-SAT + ASPP progressive 288x288 decoder (~3.74M params)
  - `--num_rounds 3 --anchor_ckpt ... --freeze_round1_anchor` (`B <-> B` self-recursion):
    Re-enters frozen DINOv3-SAT late blocks `layers[18:24]` with entropy-routed sparse feedback + CSPR!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from georecvit.data import build_rs_datasets, load_yaml_config
from georecvit.losses import MultiRoundSegmentationLoss
from georecvit.models import DINOv3Expert, DINOv3MultiLayerFPNSegmenter, DINOv3OnlySegmenter
from georecvit.utils import (
    SegmentationMeter,
    assert_expected_norm_buffers,
    atomic_json_dump,
    atomic_save_resume_checkpoint,
    atomic_torch_save,
    build_dataset_manifest,
    capture_rng_state,
    collect_runtime_fingerprint,
    compute_confusion_matrix,
    compute_per_image_miou,
    extract_boundary_mask,
    file_sha256,
    load_and_verify_resume_checkpoint,
    restore_rng_state,
    split_train_dev_dataset,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Baseline 1b (B) and B<->B Self-Recursion on Frozen DINOv3-SAT.")
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--dinov3_dir", type=str, required=True)
    p.add_argument("--cache_dir", type=str, default="/content/georecvit_cache/datasets")
    p.add_argument("--save_dir", type=str, default="/content/georecvit_cache/checkpoints/dinov3_only")
    p.add_argument("--output_json", type=str, default="")
    p.add_argument("--anchor_ckpt", type=str, default="", help="Optional Round-1 DINOv3-Only ckpt for Stage 2b B<->B")
    p.add_argument("--freeze_round1_anchor", action="store_true")
    p.add_argument("--anchor_perturb_prob", type=float, default=0.0)
    p.add_argument("--num_rounds", type=int, default=1)
    p.add_argument("--top_m_windows", type=int, default=3)
    p.add_argument("--dinov3_split_layer", type=int, default=18)
    p.add_argument("--active_refine_weight", type=float, default=1.5)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--hidden_dim", type=int, default=256)
    p.add_argument("--dinov3_resolution", type=int, default=0, help="Override DINOv3 input resolution (e.g. 1024; 0 uses yaml default 512)")
    p.add_argument("--out_size", type=int, default=288, help="Output logit grid size (288 default; 256 matches SAM 2.1 native logit grid)")
    p.add_argument("--decoder_type", type=str, default="aspp", choices=["aspp", "multilayer_fpn"], help="Single-layer ASPP vs 4-layer ViT-UPerNet/FPN decoder")
    p.add_argument("--target_grid_size", type=int, default=0, help="Target feature grid for ASPP (0 = auto: 64 for res>=1024 else 72)")
    p.add_argument("--max_train_samples", type=int, default=-1)
    p.add_argument("--max_val_samples", type=int, default=-1)
    p.add_argument("--dev_val_fraction", type=float, default=0.0, help="If >0 (e.g. 0.10), hold out deterministic internal dev split from train for best-checkpoint selection and evaluate official val ONCE at end")
    p.add_argument("--dev_split_seed", type=int, default=None, help="Optional fixed seed for train/dev split (defaults to --seed)")
    p.add_argument("--eval_full_val", action="store_true")
    p.add_argument("--precision", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save_resume_ckpt", action="store_true", help="Atomically save and read-back verify full per-epoch resume checkpoint")
    p.add_argument("--resume_ckpt", type=str, default="", help="Resume training from a verified per-epoch resume checkpoint")
    p.add_argument("--stop_after_epoch", type=int, default=0, help="Optional early exit after epoch N (for resume verification)")
    p.add_argument("--allow_synthetic_norm", action="store_true", help="Skip SAT runtime norm assertions (synthetic CPU tests only)")
    return p.parse_args()


def _non_backbone_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if not k.startswith("dinov3_expert.")
    }


def _load_non_backbone_state_strict(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    expected = {k for k in model.state_dict().keys() if not k.startswith("dinov3_expert.")}
    got = set(state.keys())
    if expected != got:
        raise RuntimeError(
            f"Non-backbone state key mismatch: missing={sorted(expected - got)}, unexpected={sorted(got - expected)}"
        )
    res = model.load_state_dict(state, strict=False)
    bad_missing = [k for k in res.missing_keys if not k.startswith("dinov3_expert.")]
    if bad_missing or res.unexpected_keys:
        raise RuntimeError(
            f"Strict non-backbone load failed: missing={bad_missing}, unexpected={list(res.unexpected_keys)}"
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(
    model: DINOv3OnlySegmenter,
    val_loader: DataLoader,
    class_names: list[str],
    ignore_index: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    num_rounds: int,
    top_m_windows: int,
    desc_prefix: str = "Val",
    collect_cm: bool = True,
) -> dict:
    model.eval()
    meters = [SegmentationMeter(len(class_names), class_names, ignore_index) for _ in range(num_rounds)]
    boundary_meters = [SegmentationMeter(len(class_names), class_names, ignore_index) for _ in range(num_rounds)]
    active_meters = (
        [SegmentationMeter(len(class_names), class_names, ignore_index) for _ in range(num_rounds)]
        if num_rounds > 1
        else None
    )
    per_img_miou = {f"R={r + 1}": [] for r in range(num_rounds)}
    per_img_bnd_miou = {f"R={r + 1}": [] for r in range(num_rounds)}
    per_tile_cm = {f"R={r + 1}": [] for r in range(num_rounds)}
    per_tile_bnd_cm = {f"R={r + 1}": [] for r in range(num_rounds)}
    sample_ids: list[str] = []
    t_total = 0.0
    n_img = 0
    for batch in tqdm(val_loader, desc=f"{desc_prefix}(DINOv3 R={num_rounds},M={top_m_windows})", leave=False):
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        batch_ids = batch.get("sample_id")
        if batch_ids is not None:
            sample_ids.extend(str(s) for s in batch_ids)
        else:
            sample_ids.extend(str(n_img + b) for b in range(images.shape[0]))
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(images, num_rounds=num_rounds, top_m_windows=top_m_windows)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_total += time.perf_counter() - t0
        n_img += images.shape[0]

        bmask = extract_boundary_mask(masks, ignore_index=ignore_index, radius=4)
        b_targets = torch.where(bmask, masks, torch.full_like(masks, ignore_index))

        union_active = None
        if active_meters is not None and out.get("active_masks_hi"):
            u = torch.stack(out["active_masks_hi"], dim=0).amax(dim=0)
            u_up = F.interpolate(u, size=masks.shape[-2:], mode="nearest").squeeze(1) > 0.5
            union_active = torch.where(u_up, masks, torch.full_like(masks, ignore_index))

        for r, lg in enumerate(out["round_logits"]):
            lg_up = F.interpolate(lg.float(), size=masks.shape[-2:], mode="bilinear", align_corners=False)
            pred = lg_up.argmax(dim=1)
            meters[r].update(pred, masks)
            boundary_meters[r].update(pred, b_targets)
            if active_meters is not None and union_active is not None:
                active_meters[r].update(pred, union_active)
            rk = f"R={r + 1}"
            for b in range(pred.shape[0]):
                per_img_miou[rk].append(
                    compute_per_image_miou(pred[b], masks[b], len(class_names), ignore_index)
                )
                per_img_bnd_miou[rk].append(
                    compute_per_image_miou(pred[b], b_targets[b], len(class_names), ignore_index)
                )
                if collect_cm:
                    per_tile_cm[rk].append(
                        compute_confusion_matrix(pred[b], masks[b], len(class_names), ignore_index)
                    )
                    per_tile_bnd_cm[rk].append(
                        compute_confusion_matrix(pred[b], b_targets[b], len(class_names), ignore_index)
                    )

    per_round = [m.compute() for m in meters]
    final_rk = f"R={num_rounds}"
    res = {
        "final": per_round[-1],
        "per_round_mIoU": [r["mIoU"] for r in per_round],
        "boundary_per_round_mIoU": [m.compute()["mIoU"] for m in boundary_meters],
        "active_window_per_round_mIoU": (
            [m.compute()["mIoU"] for m in active_meters] if active_meters is not None else []
        ),
        "sample_ids": sample_ids,
        "per_image_val_mIoU": per_img_miou[final_rk],
        "per_image_by_round_mIoU": per_img_miou,
        "per_image_by_round_bnd_mIoU": per_img_bnd_miou,
        "avg_val_latency_ms": round(1000.0 * t_total / max(n_img, 1), 2),
        "per_round": per_round,
    }
    if collect_cm:
        res["per_tile_cm"] = per_tile_cm
        res["per_tile_bnd_cm"] = per_tile_bnd_cm
    return res


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    cfg = load_yaml_config(args.config)
    ds_cfg = cfg["dataset"]
    t_cfg = cfg["train_outer"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.precision]
    use_amp = device.type == "cuda" and args.precision != "fp32"

    dinov3_res = int(args.dinov3_resolution) if int(args.dinov3_resolution) > 0 else int(ds_cfg.get("dinov3_resolution", 512))
    t_grid = int(args.target_grid_size) if int(args.target_grid_size) > 0 else (64 if dinov3_res >= 1024 else 72)
    dinov3 = DINOv3Expert(
        model_path=args.dinov3_dir,
        input_size=dinov3_res,
        target_grid_hw=(t_grid, t_grid),
        split_layer_idx=int(args.dinov3_split_layer),
        use_grad_checkpoint=True,
        dtype=amp_dtype if use_amp else torch.float32,
    )
    if not args.allow_synthetic_norm:
        norm_info = assert_expected_norm_buffers(dinov3=dinov3)
    else:
        norm_info = {
            "dinov3_pixel_mean": [round(float(x), 6) for x in dinov3.pixel_mean.view(-1).tolist()],
            "dinov3_pixel_std": [round(float(x), 6) for x in dinov3.pixel_std.view(-1).tolist()],
        }
    if args.decoder_type == "multilayer_fpn":
        model = DINOv3MultiLayerFPNSegmenter(
            dinov3_expert=dinov3,
            num_classes=int(ds_cfg["num_classes"]),
            hidden_dim=args.hidden_dim,
            out_size=int(args.out_size),
        ).to(device)
    else:
        model = DINOv3OnlySegmenter(
            dinov3_expert=dinov3,
            num_classes=int(ds_cfg["num_classes"]),
            hidden_dim=args.hidden_dim,
            out_size=int(args.out_size),
            num_rounds=args.num_rounds,
            top_m_windows=args.top_m_windows,
            anchor_perturb_prob=args.anchor_perturb_prob,
        ).to(device)
    if args.anchor_ckpt:
        ckpt = torch.load(args.anchor_ckpt, map_location="cpu")
        state = ckpt.get("decoder", ckpt)
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"[dinov3_only] Loaded anchor {args.anchor_ckpt} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
    if args.freeze_round1_anchor:
        model.freeze_round1_anchor()
        print("[dinov3_only] Froze Round-1 decoder for decoupled B<->B self-recursion!", flush=True)

    param_info = model.count_parameters()
    print(f"[dinov3_only] R={args.num_rounds}, M={args.top_m_windows}, Params: {param_info}", flush=True)

    full_train_ds, official_val_ds = build_rs_datasets(
        cfg,
        cache_dir=args.cache_dir,
        max_train_samples=(args.max_train_samples if args.max_train_samples > 0 else None),
        max_val_samples=(args.max_val_samples if args.max_val_samples > 0 else None),
    )
    dev_ds = None
    if args.dev_val_fraction > 0.0:
        dev_seed = args.seed if args.dev_split_seed is None else int(args.dev_split_seed)
        train_ds, dev_ds = split_train_dev_dataset(
            full_train_ds,
            dev_fraction=args.dev_val_fraction,
            seed=dev_seed,
        )
        select_ds = dev_ds
        select_split = "internal_dev"
        print(
            f"[dinov3_only] Internal dev split active (frac={args.dev_val_fraction}, seed={dev_seed}): "
            f"train={len(train_ds)}, dev={len(dev_ds)}, official_val={len(official_val_ds)}",
            flush=True,
        )
    else:
        train_ds = full_train_ds
        select_ds = official_val_ds
        select_split = "official_val"

    runtime_fp = collect_runtime_fingerprint(
        __file__,
        model_dirs={"dinov3": args.dinov3_dir},
    )
    model_cfg_dict = {
        "decoder_type": args.decoder_type,
        "hidden_dim": int(args.hidden_dim),
        "dinov3_resolution": dinov3_res,
        "dinov3_split_layer": int(args.dinov3_split_layer),
        "target_grid_size": t_grid,
        "out_size": int(args.out_size),
        "num_rounds": int(args.num_rounds),
        "top_m_windows": int(args.top_m_windows),
    }
    manifest = build_dataset_manifest(
        train_ds,
        official_val_ds,
        dev_ds=dev_ds,
        extra={
            "dataset": ds_cfg["name"],
            "seed": args.seed,
            "precision": args.precision,
            "hidden_dim": int(args.hidden_dim),
            "decoder_type": args.decoder_type,
            "dinov3_resolution": dinov3_res,
            "target_grid_size": t_grid,
            "out_size": int(args.out_size),
            "dinov3_pixel_mean": norm_info["dinov3_pixel_mean"],
            "dinov3_pixel_std": norm_info["dinov3_pixel_std"],
            "params": param_info,
            "torch_version": torch.__version__,
            "runtime_fingerprint": runtime_fp,
            "selection_split": select_split,
            "dev_val_fraction": float(args.dev_val_fraction),
            "args": vars(args),
        },
        assert_no_overlap=True,
        include_all_ids=True,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        drop_last=(len(train_ds) >= args.batch_size),
    )
    select_loader = DataLoader(select_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)
    official_val_loader = DataLoader(official_val_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    criterion = MultiRoundSegmentationLoss(
        ignore_index=int(ds_cfg.get("ignore_index", 255)),
        non_last_loss_weight=(0.25 if args.num_rounds > 1 else 0.0),
        ce_weight=float(t_cfg.get("ce_weight", 1.0)),
        dice_weight=float(t_cfg.get("dice_weight", 1.0)),
        focal_weight=float(t_cfg.get("focal_weight", 0.5)),
        active_refine_weight=(args.active_refine_weight if args.num_rounds > 1 else 0.0),
        active_dice_weight=1.0,
        boundary_weight=0.5,
        skip_round1_loss=bool(args.freeze_round1_anchor),
    )
    params = model.trainable_parameters()
    decay_params = [p for p in params if p.ndim >= 2]
    no_decay_params = [p for p in params if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
    )
    total_opt_steps = max(1, (args.epochs * len(train_loader)) // args.grad_accum)
    warmup_steps = max(1, int(total_opt_steps * float(t_cfg.get("warmup_ratio", 0.08))))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(args.precision == "fp16" and device.type == "cuda"))

    class_names = ds_cfg["class_names"]
    ignore_index = int(ds_cfg.get("ignore_index", 255))
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    split_hashes = {
        "train_ids_sha256": manifest.get("train_ids_sha256"),
        "dev_ids_sha256": manifest.get("dev_ids_sha256"),
        "val_ids_sha256": manifest.get("val_ids_sha256"),
    }
    effective_train_fp = {
        "dataset": ds_cfg["name"],
        "config_sha256": file_sha256(args.config),
        "seed": int(args.seed),
        "dev_split_seed": int(args.seed if args.dev_split_seed is None else args.dev_split_seed),
        "dev_val_fraction": float(args.dev_val_fraction),
        "model_config": model_cfg_dict,
        "norm_buffers": norm_info,
        "weight_shas": runtime_fp["weight_shas"],
        "train_hparams": {
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "grad_accum": int(args.grad_accum),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "warmup_ratio": float(t_cfg.get("warmup_ratio", 0.08)),
            "precision": args.precision,
            "num_rounds": int(args.num_rounds),
            "top_m_windows": int(args.top_m_windows),
            "ce_weight": float(t_cfg.get("ce_weight", 1.0)),
            "dice_weight": float(t_cfg.get("dice_weight", 1.0)),
            "focal_weight": float(t_cfg.get("focal_weight", 0.5)),
            "active_refine_weight": float(args.active_refine_weight),
            "freeze_round1_anchor": bool(args.freeze_round1_anchor),
            "anchor_perturb_prob": float(args.anchor_perturb_prob),
            "max_train_samples": int(args.max_train_samples),
            "max_val_samples": int(args.max_val_samples),
        },
    }
    source_version = {
        "git_commit": runtime_fp["git_commit"],
        "script_sha256": runtime_fp["script_sha256"],
    }

    best_miou = -1.0
    best_epoch = 0
    best_state = None
    best_meta = None
    best_eval_res: dict | None = None
    best_per_image_val_miou: list = []
    best_per_image_by_round_miou: dict = {}
    best_per_image_by_round_bnd_miou: dict = {}
    history = []
    opt_steps_done = 0
    elapsed_prior = 0.0
    start_epoch = 1

    if args.resume_ckpt:
        rckpt = load_and_verify_resume_checkpoint(
            args.resume_ckpt,
            expected_split_hashes=split_hashes,
            expected_effective_fingerprint=effective_train_fp,
            expected_source_version=source_version,
        )
        _load_non_backbone_state_strict(model, rckpt["model_state"])
        optimizer.load_state_dict(rckpt["optimizer_state"])
        scheduler.load_state_dict(rckpt["scheduler_state"])
        scaler.load_state_dict(rckpt["scaler_state"])
        best_miou = float(rckpt["best_miou"])
        best_epoch = int(rckpt["best_epoch"])
        best_state = rckpt["best_state"]
        best_meta = rckpt.get("best_meta")
        best_eval_res = rckpt.get("best_eval_res")
        best_per_image_val_miou = list(rckpt.get("best_per_image_val_miou", []))
        best_per_image_by_round_miou = rckpt.get("best_per_image_by_round_miou", {})
        best_per_image_by_round_bnd_miou = rckpt.get("best_per_image_by_round_bnd_miou", {})
        history = list(rckpt["history"])
        opt_steps_done = int(rckpt["opt_steps_done"])
        elapsed_prior = float(rckpt.get("elapsed_sec_prior", 0.0))
        start_epoch = int(rckpt["epoch"]) + 1
        # Unconditionally atomically overwrite dinov3_only_best.pt from verified resume best_state
        # so pre-existing stale files in save_dir can NEVER mix into official eval or archival.
        if best_state is None:
            raise RuntimeError("Resume checkpoint has best_state=None; cannot guarantee consistent best weights.")
        atomic_torch_save(
            {
                "decoder": best_state,
                "meta": best_meta if best_meta is not None else (history[best_epoch - 1] if best_epoch > 0 else {}),
                "params": param_info,
            },
            save_dir / "dinov3_only_best.pt",
        )
        restore_rng_state(rckpt["rng_state"])
        print(
            f"[dinov3_only] Resumed verified checkpoint from {args.resume_ckpt}: "
            f"completed_ep={start_epoch - 1}, opt_steps={opt_steps_done}, best_ep={best_epoch} ({best_miou:.2f}%)",
            flush=True,
        )

    t0 = time.time()

    for ep in range(start_epoch, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_acc = 0.0
        steps = 0
        for step_idx, batch in enumerate(tqdm(train_loader, desc=f"DINOv3(R={args.num_rounds})-Ep {ep}/{args.epochs}"), start=1):
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(images, num_rounds=args.num_rounds, top_m_windows=args.top_m_windows)
                losses = criterion(out["round_logits"], masks, active_masks_hi=out.get("active_masks_hi"))
                loss = losses["loss"] / args.grad_accum
            scaler.scale(loss).backward()
            loss_acc += float(losses["loss"].item())
            steps += 1
            if step_idx % args.grad_accum == 0 or step_idx == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                opt_steps_done += 1

        val_res = evaluate(
            model,
            select_loader,
            class_names,
            ignore_index,
            device,
            amp_dtype,
            use_amp,
            args.num_rounds,
            args.top_m_windows,
            desc_prefix=("Dev" if dev_ds is not None else "Val"),
            collect_cm=(dev_ds is None),
        )
        cur_miou = float(val_res["final"]["mIoU"])
        rec = {
            "epoch": ep,
            "selection_split": select_split,
            "train_loss": round(loss_acc / max(steps, 1), 4),
            "val_mIoU": cur_miou,
            "val_per_round_mIoU": val_res["per_round_mIoU"],
            "boundary_per_round_mIoU": val_res["boundary_per_round_mIoU"],
            "active_window_per_round_mIoU": val_res["active_window_per_round_mIoU"],
            "avg_val_latency_ms": val_res["avg_val_latency_ms"],
            "val_mF1": val_res["final"]["mF1"],
            "val_OA": val_res["final"]["OA"],
            "per_class_IoU": val_res["final"]["per_class_IoU"],
            "opt_steps_done": opt_steps_done,
            "elapsed_sec": round(elapsed_prior + (time.time() - t0), 1),
        }
        history.append(rec)
        split_tag = "dev_mIoU" if dev_ds is not None else "val_mIoU"
        print(
            f"[dinov3_only] ep={ep}/{args.epochs} loss={rec['train_loss']:.4f} "
            f"{split_tag}={cur_miou:.2f} rounds={rec['val_per_round_mIoU']} "
            f"bnd={rec['boundary_per_round_mIoU']} active={rec['active_window_per_round_mIoU']} "
            f"ms={rec['avg_val_latency_ms']}",
            flush=True,
        )
        cur_state_cpu = _non_backbone_state(model)
        if cur_miou > best_miou:
            best_miou = cur_miou
            best_epoch = ep
            best_meta = dict(rec)
            best_eval_res = val_res
            best_per_image_val_miou = val_res["per_image_val_mIoU"]
            best_per_image_by_round_miou = val_res["per_image_by_round_mIoU"]
            best_per_image_by_round_bnd_miou = val_res["per_image_by_round_bnd_mIoU"]
            best_state = {k: v.clone() for k, v in cur_state_cpu.items()}
            atomic_torch_save({"decoder": best_state, "meta": rec, "params": param_info}, save_dir / "dinov3_only_best.pt")

        if args.save_resume_ckpt:
            resume_payload = {
                "epoch": ep,
                "opt_steps_done": opt_steps_done,
                "elapsed_sec_prior": elapsed_prior + (time.time() - t0),
                "model_state": cur_state_cpu,
                "best_state": best_state,
                "best_meta": best_meta,
                "best_miou": best_miou,
                "best_epoch": best_epoch,
                "best_eval_res": best_eval_res if dev_ds is None else None,
                "best_per_image_val_miou": best_per_image_val_miou,
                "best_per_image_by_round_miou": best_per_image_by_round_miou,
                "best_per_image_by_round_bnd_miou": best_per_image_by_round_bnd_miou,
                "history": history,
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "scaler_state": scaler.state_dict(),
                "rng_state": capture_rng_state(),
                "split_hashes": split_hashes,
                "effective_train_fingerprint": effective_train_fp,
                "config": {
                    "dataset": ds_cfg["name"],
                    "seed": args.seed,
                    "model_config": model_cfg_dict,
                    "args": vars(args),
                },
                "source_version": source_version,
            }
            # Immutable per-epoch filename eliminates concurrent read/replace races
            atomic_save_resume_checkpoint(resume_payload, save_dir / f"resume_ep{ep}.pt")
        if args.stop_after_epoch > 0 and ep >= args.stop_after_epoch:
            print(f"[dinov3_only] Early stop after epoch {ep} (--stop_after_epoch={args.stop_after_epoch}).", flush=True)
            return

    final_official_val = best_eval_res
    best_ckpt = save_dir / "dinov3_only_best.pt"
    best_ckpt_sha256: str | None = None
    if dev_ds is not None and best_state is not None:
        assert best_ckpt.is_file(), f"Missing best checkpoint on disk: {best_ckpt}"
        best_ckpt_sha256 = hashlib.sha256(best_ckpt.read_bytes()).hexdigest()
        bck_disk = torch.load(best_ckpt, map_location="cpu", weights_only=True)
        if int(bck_disk.get("meta", {}).get("epoch", -1)) != int(best_epoch):
            raise RuntimeError(
                f"On-disk best checkpoint epoch mismatch: {bck_disk.get('meta', {}).get('epoch')} != {best_epoch}"
            )
        _load_non_backbone_state_strict(model, bck_disk["decoder"])
        final_official_val = evaluate(
            model,
            official_val_loader,
            class_names,
            ignore_index,
            device,
            amp_dtype,
            use_amp,
            args.num_rounds,
            args.top_m_windows,
            desc_prefix="OfficialVal",
            collect_cm=True,
        )
        best_per_image_val_miou = final_official_val["per_image_val_mIoU"]
        best_per_image_by_round_miou = final_official_val["per_image_by_round_mIoU"]
        best_per_image_by_round_bnd_miou = final_official_val["per_image_by_round_bnd_mIoU"]
        print(
            f"[dinov3_only] LOCKED BEST (ep={best_epoch}, dev={best_miou:.2f}%) -> "
            f"OFFICIAL VAL ({len(official_val_ds)} imgs): "
            f"rounds={final_official_val['per_round_mIoU']} "
            f"bnd={final_official_val['boundary_per_round_mIoU']} "
            f"mF1={final_official_val['final']['mF1']:.2f} "
            f"OA={final_official_val['final']['OA']:.2f}",
            flush=True,
        )
    elif best_ckpt.is_file():
        best_ckpt_sha256 = hashlib.sha256(best_ckpt.read_bytes()).hexdigest()

    full_val_res = None
    full_val_manifest = None
    if args.eval_full_val and best_state is not None:
        if dev_ds is not None and args.max_val_samples <= 0 and final_official_val is not None:
            full_val_res = final_official_val
            full_val_manifest = build_dataset_manifest(
                None, official_val_ds, assert_no_overlap=False, include_all_ids=True
            )
        else:
            _load_non_backbone_state_strict(model, best_state)
            _, full_val_ds = build_rs_datasets(
                cfg, cache_dir=args.cache_dir, max_train_samples=4, max_val_samples=None, allow_val_fallback=True
            )
            full_val_manifest = build_dataset_manifest(
                None, full_val_ds, assert_no_overlap=False, include_all_ids=True
            )
            full_loader = DataLoader(full_val_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)
            full_val_res = evaluate(
                model,
                full_loader,
                class_names,
                ignore_index,
                device,
                amp_dtype,
                use_amp,
                args.num_rounds,
                args.top_m_windows,
                desc_prefix="FullVal",
                collect_cm=True,
            )
            print(
                f"[dinov3_only] FULL VAL ({len(full_val_ds)} imgs): "
                f"rounds={full_val_res['per_round_mIoU']} bnd={full_val_res['boundary_per_round_mIoU']} "
                f"mF1={full_val_res['final']['mF1']:.2f} OA={full_val_res['final']['OA']:.2f}",
                flush=True,
            )

    assert final_official_val is not None
    summary = {
        "dataset": ds_cfg["name"],
        "dinov3_dir": args.dinov3_dir,
        "seed": args.seed,
        "precision": args.precision,
        "hidden_dim": int(args.hidden_dim),
        "num_rounds": args.num_rounds,
        "top_m_windows": args.top_m_windows,
        "selection_split": select_split,
        "dev_val_fraction": float(args.dev_val_fraction),
        "params": param_info,
        "opt_steps_done": opt_steps_done,
        "train_samples": len(train_ds),
        "val_samples": len(official_val_ds),
        "train_ids_sha256": manifest["train_ids_sha256"],
        "val_ids_sha256": manifest["val_ids_sha256"],
        "train_val_overlap_count": manifest["train_val_overlap_count"],
        "gpu_name": manifest["gpu_name"],
        "manifest": manifest,
        "best_epoch": best_epoch,
        "best_selection_mIoU": best_miou,
        "best_val_mIoU": float(final_official_val["final"]["mIoU"]),
        "checkpoint_best": str(best_ckpt),
        "best_ckpt_sha256": best_ckpt_sha256,
        "per_image_val_mIoU": best_per_image_val_miou,
        "per_image_by_round_mIoU": best_per_image_by_round_miou,
        "per_image_by_round_bnd_mIoU": best_per_image_by_round_bnd_miou,
        "val_sample_ids": final_official_val.get("sample_ids", []),
        "per_tile_cm": final_official_val.get("per_tile_cm", {}),
        "per_tile_bnd_cm": final_official_val.get("per_tile_bnd_cm", {}),
        "history": history,
        "final_official_val": final_official_val,
        "full_val": full_val_res,
        "full_val_manifest": full_val_manifest,
    }
    if dev_ds is not None:
        summary["dev_samples"] = len(dev_ds)
        summary["dev_history"] = history
        summary["best_dev_mIoU"] = best_miou
    atomic_json_dump(summary, save_dir / "train_history.json")
    if args.output_json:
        out_p = Path(args.output_json)
        atomic_json_dump(summary, out_p)
        print(f"[dinov3_only] Saved summary JSON to {out_p}", flush=True)


if __name__ == "__main__":
    main()
