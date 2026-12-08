#!/usr/bin/env python3
"""Stage 2: Outer-Loop Closed-Loop Multi-Round Co-Optimization (cf. RecursiveMAS `train_outer.py`).

Supports controlled experiment modes via CLI flags so all baselines share identical splits:
  - Baseline 1 (`--no_dinov3 --num_rounds 1`): Frozen SAM 3 + single-pass readout (no SAT, no recursion)
  - Baseline 2 (`--num_rounds 1`): Frozen SAM 3 + DINOv3-SAT single-pass (R=1, no feedback recursion)
  - GeoRecViT  (`--num_rounds 3 --top_m_windows 3`): Full closed-loop sparse ViT recursion!
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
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
from georecvit.models import (
    DINOv3Expert,
    GeoRecViT,
    GeoRecViTConfig,
    SAM2RecursiveBackbone,
    SAM3RecursiveBackbone,
)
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
    load_georecvit_links,
    restore_rng_state,
    save_georecvit_links,
    split_train_dev_dataset,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 2: Outer-Loop multi-round training for GeoRecViT.")
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--expert_a", type=str, default="sam3", choices=["sam3", "sam2"])
    p.add_argument("--sam3_ckpt", type=str, default="")
    p.add_argument("--sam2_dir", type=str, default="")
    p.add_argument("--dinov3_dir", type=str, default="")
    p.add_argument("--inner_ckpt", type=str, default="", help="Optional Stage 1 inner warm-start .pt")
    p.add_argument("--anchor_ckpt", type=str, default="", help="Optional Stage 2a single-pass anchor .pt")
    p.add_argument("--freeze_round1_anchor", action="store_true", help="Stage 2b: freeze Round-1 anchor and train ONLY closed-loop recursion triad")
    p.add_argument("--anchor_perturb_prob", type=float, default=0.0, help="Training-only Stochastic Anchor Denoising prob for Stage 2b (e.g. 0.70)")
    p.add_argument("--weight_decay", type=float, default=None)
    p.add_argument("--active_refine_weight", type=float, default=0.5)
    p.add_argument("--active_dice_weight", type=float, default=1.0)
    p.add_argument("--boundary_weight", type=float, default=0.5)
    p.add_argument("--cache_dir", type=str, default="/content/georecvit_cache/datasets")
    p.add_argument("--save_dir", type=str, default="/content/georecvit_cache/checkpoints/outer")
    p.add_argument("--output_json", type=str, default="", help="Optional explicit path for structured summary JSON (e.g. results/track_b/...)")
    p.add_argument("--num_rounds", type=int, default=None)
    p.add_argument("--top_m_windows", type=int, default=None)
    p.add_argument("--no_dinov3", action="store_true")
    p.add_argument("--bidir_sat_recursion", action="store_true", help="Enable full bidirectional A<->B recursion re-entering frozen DINOv3-SAT late layers")
    p.add_argument("--decoder_only_recursion", action="store_true", help="Arm 1 ablation: skip late-ViT re-entry on r>=2 and run only router + sparse_refiner on cached R1 features")
    p.add_argument("--disable_cspr", action="store_true", help="Ablate CSPR (zero scene_sim ASPP input and omit scene_proto_weight logit residual)")
    p.add_argument("--dinov3_split_layer", type=int, default=18, help="Split layer index for DINOv3 late recursion (out of 24)")
    p.add_argument("--no_detr", action="store_true")
    p.add_argument("--detr_every_round", action="store_true", help="Run full SAM 3 DETR on every round (slower)")
    p.add_argument("--no_inner_link", action="store_true")
    p.add_argument("--no_mid_injection", action="store_true", help="Gate 1 late-concat control: omit mid-trunk SpatialOuterLink injection into SAM while keeping direct F_sat readout")
    p.add_argument("--no_direct_sat_readout", action="store_true", help="Gate 1 mid-only control: keep mid-trunk SpatialLink injection while omitting direct F_sat skip into readout")
    p.add_argument("--late_cap_channels", type=int, default=0, help="Capacity-matched late-fusion residual conv width (e.g. 519; 0 disables)")
    p.add_argument("--sam_input_bottleneck", type=int, default=0, help="Gate 1 bandwidth control: downsample RGB to NxN (e.g. 512) with antialias before resizing to SAM resolution")
    p.add_argument("--dinov3_resolution", type=int, default=0, help="Optional override for DINOv3 input resolution (0 uses config default)")
    p.add_argument("--dev_val_fraction", type=float, default=0.0, help="If >0 (e.g. 0.10), hold out deterministic internal dev split from train for best.pt selection and evaluate official val ONCE at end")
    p.add_argument("--dev_split_seed", type=int, default=None, help="Optional fixed seed for train/dev split (defaults to --seed)")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--grad_accum", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--max_train_samples", type=int, default=-1)
    p.add_argument("--max_val_samples", type=int, default=-1)
    p.add_argument("--precision", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--class_chunk_size", type=int, default=2, help="Classes per DETR chunk to cap VRAM")
    p.add_argument("--seed", type=int, default=42, help="Deterministic seed for fair controlled baselines")
    p.add_argument("--save_resume_ckpt", action="store_true", help="Atomically save and read-back verify full per-epoch resume checkpoint")
    p.add_argument("--resume_ckpt", type=str, default="", help="Resume training from a verified per-epoch resume checkpoint")
    p.add_argument("--stop_after_epoch", type=int, default=0, help="Optional early exit after epoch N (for resume verification)")
    p.add_argument("--allow_synthetic_norm", action="store_true", help="Skip SAT/SAM2 runtime norm assertions (synthetic CPU tests only)")
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(
    model: GeoRecViT,
    val_loader: DataLoader,
    class_prompts: list[str],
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
    for batch in tqdm(val_loader, desc=f"{desc_prefix}(R={num_rounds},M={top_m_windows})", leave=False):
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
            out = model(
                images,
                class_prompts=class_prompts,
                num_rounds=num_rounds,
                top_m_windows=top_m_windows,
            )
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_total += time.perf_counter() - t0
        n_img += images.shape[0]

        bmask = extract_boundary_mask(masks, ignore_index=ignore_index, radius=4)
        boundary_targets = torch.where(bmask, masks, torch.full_like(masks, ignore_index))

        union_active = None
        if active_meters is not None and out.get("active_masks_hi"):
            u = torch.stack(out["active_masks_hi"], dim=0).amax(dim=0)  # [B, 1, 288, 288]
            u_up = F.interpolate(u, size=masks.shape[-2:], mode="nearest").squeeze(1) > 0.5
            union_active = torch.where(u_up, masks, torch.full_like(masks, ignore_index))

        for r, lg in enumerate(out["round_logits"]):
            lg_up = F.interpolate(lg.float(), size=masks.shape[-2:], mode="bilinear", align_corners=False)
            pred = lg_up.argmax(dim=1)
            meters[r].update(pred, masks)
            boundary_meters[r].update(pred, boundary_targets)
            if active_meters is not None and union_active is not None:
                active_meters[r].update(pred, union_active)
            rk = f"R={r + 1}"
            for b in range(pred.shape[0]):
                per_img_miou[rk].append(
                    compute_per_image_miou(pred[b], masks[b], len(class_names), ignore_index)
                )
                per_img_bnd_miou[rk].append(
                    compute_per_image_miou(pred[b], boundary_targets[b], len(class_names), ignore_index)
                )
                if collect_cm:
                    per_tile_cm[rk].append(
                        compute_confusion_matrix(pred[b], masks[b], len(class_names), ignore_index)
                    )
                    per_tile_bnd_cm[rk].append(
                        compute_confusion_matrix(pred[b], boundary_targets[b], len(class_names), ignore_index)
                    )

    per_round = [m.compute() for m in meters]
    boundary_per_round_miou = [m.compute()["mIoU"] for m in boundary_meters]
    active_per_round_miou = (
        [m.compute()["mIoU"] for m in active_meters] if active_meters is not None else []
    )
    res = {
        "final": per_round[-1],
        "per_round_mIoU": [r["mIoU"] for r in per_round],
        "boundary_per_round_mIoU": boundary_per_round_miou,
        "active_window_per_round_mIoU": active_per_round_miou,
        "sample_ids": sample_ids,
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
    m_cfg = cfg["model"]
    t_cfg = cfg["train_outer"]

    num_rounds = args.num_rounds if args.num_rounds is not None else int(m_cfg.get("num_recursive_rounds", 3))
    top_m = args.top_m_windows if args.top_m_windows is not None else int(m_cfg.get("sparse_top_windows", 3))
    epochs = args.epochs or int(t_cfg["epochs"])
    batch_size = args.batch_size or int(t_cfg["batch_size"])
    grad_accum = args.grad_accum or int(t_cfg.get("grad_accum_steps", 8))
    lr = args.lr or float(t_cfg["lr"])
    use_dinov3 = (not args.no_dinov3) and bool(m_cfg.get("use_dinov3", True)) and bool(args.dinov3_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.precision]
    use_amp = device.type == "cuda" and args.precision != "fp32"

    if args.expert_a == "sam2":
        sam3_wrapper = SAM2RecursiveBackbone.from_pretrained(
            model_path=args.sam2_dir,
            resolution=1024,
            use_grad_checkpoint=True,
            dtype=amp_dtype if use_amp else torch.float32,
            input_bottleneck_res=int(args.sam_input_bottleneck),
        )
    else:
        from sam3.model_builder import build_sam3_image_model

        sam3_model = build_sam3_image_model(
            checkpoint_path=args.sam3_ckpt,
            load_from_HF=False,
            device=str(device),
            eval_mode=True,
            enable_segmentation=True,
            enable_inst_interactivity=False,
        )
        if use_amp:
            # Cast heavy frozen backbone Linear/Conv/Embedding weights to fp16/bf16 (-1.5 GB VRAM)
            # while keeping norms and DETR decoder (which disables autocast in FFN) in fp32.
            for mod in sam3_model.backbone.modules():
                if isinstance(mod, (torch.nn.Linear, torch.nn.Conv2d, torch.nn.ConvTranspose2d, torch.nn.Embedding)):
                    mod.to(dtype=amp_dtype)
        sam3_wrapper = SAM3RecursiveBackbone(
            sam3_model=sam3_model,
            split_block_idx=int(m_cfg.get("split_block_idx", 24)),
            resolution=int(ds_cfg.get("sam3_resolution", 1008)),
            use_grad_checkpoint=True,
            class_chunk_size=args.class_chunk_size,
        )
    dinov3_res = int(args.dinov3_resolution) if int(args.dinov3_resolution) > 0 else int(ds_cfg.get("dinov3_resolution", 512))
    dinov3 = (
        DINOv3Expert(
            model_path=args.dinov3_dir,
            input_size=dinov3_res,
            target_grid_hw=sam3_wrapper.grid_hw,
            split_layer_idx=int(args.dinov3_split_layer),
            use_grad_checkpoint=True,
            dtype=amp_dtype if use_amp else torch.float32,
        )
        if use_dinov3
        else None
    )

    if not args.allow_synthetic_norm:
        norm_info = assert_expected_norm_buffers(
            dinov3=dinov3,
            sam2=(sam3_wrapper if args.expert_a == "sam2" else None),
        )
    else:
        norm_info = {
            "dinov3_pixel_mean": [round(float(x), 6) for x in dinov3.pixel_mean.view(-1).tolist()] if dinov3 is not None else None,
            "dinov3_pixel_std": [round(float(x), 6) for x in dinov3.pixel_std.view(-1).tolist()] if dinov3 is not None else None,
            "sam2_pixel_mean": [round(float(x), 6) for x in sam3_wrapper.pixel_mean.view(-1).tolist()] if hasattr(sam3_wrapper, "pixel_mean") else None,
            "sam2_pixel_std": [round(float(x), 6) for x in sam3_wrapper.pixel_std.view(-1).tolist()] if hasattr(sam3_wrapper, "pixel_std") else None,
        }

    model_cfg = GeoRecViTConfig(
        num_classes=int(ds_cfg["num_classes"]),
        pe_dim=sam3_wrapper.embed_dim,
        sat_dim=dinov3.embed_dim if dinov3 is not None else 1024,
        decoder_dim=sam3_wrapper.d_model,
        window_size=sam3_wrapper.window_size,
        num_recursive_rounds=num_rounds,
        sparse_top_windows=top_m,
        use_sam3_detr=bool(getattr(sam3_wrapper, "has_detr", True)) and (not args.no_detr) and bool(m_cfg.get("use_sam3_detr", True)),
        detr_round1_only=(not args.detr_every_round) and bool(m_cfg.get("detr_round1_only", True)),
        use_dinov3=use_dinov3,
        use_inner_link=(not args.no_inner_link) and bool(m_cfg.get("use_inner_link", True)),
        use_feedback_loop=(num_rounds > 1) and bool(m_cfg.get("use_feedback_loop", True)),
        bidir_sat_recursion=bool(args.bidir_sat_recursion) and (not args.decoder_only_recursion),
        anchor_perturb_prob=float(args.anchor_perturb_prob),
        decoder_only_recursion=bool(args.decoder_only_recursion),
        disable_cspr=bool(args.disable_cspr),
        use_mid_injection=(not args.no_mid_injection),
        use_direct_sat_readout=(not args.no_direct_sat_readout),
        late_cap_channels=int(args.late_cap_channels),
    )
    model = GeoRecViT(sam3_wrapper, dinov3, model_cfg).to(device)
    if args.inner_ckpt:
        loaded = load_georecvit_links(model, args.inner_ckpt, strict=False)
        print(f"[outer] Loaded inner warm-start from {args.inner_ckpt}: {list(loaded.keys())}", flush=True)
    if args.anchor_ckpt:
        loaded = load_georecvit_links(model, args.anchor_ckpt, strict=False)
        print(f"[outer] Loaded Stage 2a anchor from {args.anchor_ckpt}: {list(loaded.keys())}", flush=True)
        if args.freeze_round1_anchor:
            expected_anchor = [
                n for n in ("sat_outer_link", "inner_link", "readout")
                if getattr(model, n, None) is not None
            ]
            missing_anchor = [n for n in expected_anchor if n not in loaded]
            if missing_anchor:
                raise RuntimeError(
                    f"Anchor checkpoint '{args.anchor_ckpt}' is missing Round-1 anchor module(s) "
                    f"{missing_anchor} required by the current model (e.g., check --no_inner_link). "
                    "Refusing to freeze randomly initialized anchor weights."
                )
    if args.freeze_round1_anchor:
        model.freeze_round1_anchor()
        print("[outer] Froze Round-1 anchor (sat_outer_link, inner_link, readout) for Stage 2b recursion!", flush=True)

    param_info = model.count_parameters()
    print(f"[outer] Model config: {model_cfg}", flush=True)
    print(f"[outer] Params: {param_info}", flush=True)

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
            f"[outer] Internal dev split active (frac={args.dev_val_fraction}, seed={dev_seed}): "
            f"train={len(train_ds)}, dev={len(dev_ds)}, official_val={len(official_val_ds)}",
            flush=True,
        )
    else:
        train_ds = full_train_ds
        select_ds = official_val_ds
        select_split = "official_val"

    num_windows = (
        (sam3_wrapper.grid_hw[0] // sam3_wrapper.window_size)
        * (sam3_wrapper.grid_hw[1] // sam3_wrapper.window_size)
    )
    runtime_fp = collect_runtime_fingerprint(
        __file__,
        model_dirs={
            "dinov3": args.dinov3_dir if use_dinov3 else "",
            "sam2": args.sam2_dir if args.expert_a == "sam2" else "",
        },
    )
    sat_readout_executed = bool(model_cfg.use_dinov3 and model_cfg.use_direct_sat_readout)
    active_r1_params = sum(
        p.numel()
        for mname, mod in model.trainable_modules().items()
        if mname != "router"
        for pname, p in mod.named_parameters()
        if p.requires_grad
        and not (
            args.expert_a == "sam2"
            and mname == "readout"
            and pname in ("sem_scale", "inst_scale")
        )
        and not (
            (not sat_readout_executed)
            and mname == "readout"
            and pname.startswith("sat_to_fpn.")
        )
    )
    manifest = build_dataset_manifest(
        train_ds,
        official_val_ds,
        dev_ds=dev_ds,
        extra={
            "dataset": ds_cfg["name"],
            "expert_a": args.expert_a,
            "precision": args.precision,
            "num_rounds": num_rounds,
            "top_m_windows": top_m,
            "num_windows": num_windows,
            "selection_split": select_split,
            "dev_val_fraction": float(args.dev_val_fraction),
            "model_config": asdict(model_cfg),
            "params": param_info,
            "active_r1_params": int(active_r1_params),
            "late_cap_channels": int(args.late_cap_channels),
            "seed": args.seed,
            "dinov3_resolution": dinov3_res if use_dinov3 else None,
            "dinov3_pixel_mean": norm_info["dinov3_pixel_mean"],
            "dinov3_pixel_std": norm_info["dinov3_pixel_std"],
            "sam2_pixel_mean": norm_info["sam2_pixel_mean"],
            "sam2_pixel_std": norm_info["sam2_pixel_std"],
            "sam_input_bottleneck": int(args.sam_input_bottleneck),
            "torch_version": torch.__version__,
            "runtime_fingerprint": runtime_fp,
            "args": vars(args),
        },
        assert_no_overlap=True,
        include_all_ids=True,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        drop_last=(len(train_ds) >= batch_size),
    )
    select_loader = DataLoader(select_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)
    official_val_loader = DataLoader(official_val_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    criterion = MultiRoundSegmentationLoss(
        ignore_index=int(ds_cfg.get("ignore_index", 255)),
        non_last_loss_weight=float(t_cfg.get("non_last_loss_weight", 0.2)),
        ce_weight=float(t_cfg.get("ce_weight", 1.0)),
        dice_weight=float(t_cfg.get("dice_weight", 1.0)),
        focal_weight=float(t_cfg.get("focal_weight", 0.5)),
        active_refine_weight=float(args.active_refine_weight),
        active_dice_weight=float(args.active_dice_weight),
        boundary_weight=float(args.boundary_weight),
        skip_round1_loss=bool(args.freeze_round1_anchor),
    )
    params = model.trainable_parameters()
    wd = args.weight_decay if args.weight_decay is not None else float(t_cfg.get("weight_decay", 0.01))
    # Never apply weight decay to 1D/scalar gates, scales, biases, or norm weights
    decay_params = [p for p in params if p.ndim >= 2]
    no_decay_params = [p for p in params if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": wd},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )
    total_opt_steps = max(1, (epochs * len(train_loader)) // grad_accum)
    warmup_steps = max(1, int(total_opt_steps * float(t_cfg.get("warmup_ratio", 0.08))))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        import math
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(args.precision == "fp16" and device.type == "cuda"))

    class_prompts = ds_cfg["class_prompts"]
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
        "expert_a": args.expert_a,
        "seed": int(args.seed),
        "dev_split_seed": int(args.seed if args.dev_split_seed is None else args.dev_split_seed),
        "dev_val_fraction": float(args.dev_val_fraction),
        "model_config": asdict(model_cfg),
        "dinov3_resolution": dinov3_res if use_dinov3 else None,
        "dinov3_split_layer": int(args.dinov3_split_layer) if use_dinov3 else None,
        "sam_input_bottleneck": int(args.sam_input_bottleneck),
        "norm_buffers": norm_info,
        "weight_shas": runtime_fp["weight_shas"],
        "train_hparams": {
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "grad_accum": int(grad_accum),
            "lr": float(lr),
            "weight_decay": float(wd),
            "warmup_ratio": float(t_cfg.get("warmup_ratio", 0.08)),
            "precision": args.precision,
            "num_rounds": int(num_rounds),
            "top_m_windows": int(top_m),
            "ce_weight": float(t_cfg.get("ce_weight", 1.0)),
            "dice_weight": float(t_cfg.get("dice_weight", 1.0)),
            "focal_weight": float(t_cfg.get("focal_weight", 0.5)),
            "non_last_loss_weight": float(t_cfg.get("non_last_loss_weight", 0.2)),
            "active_refine_weight": float(args.active_refine_weight),
            "active_dice_weight": float(args.active_dice_weight),
            "boundary_weight": float(args.boundary_weight),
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
    best_state: dict | None = None
    best_meta: dict | None = None
    best_eval_res: dict | None = None
    best_per_image_miou: dict = {}
    best_per_image_bnd_miou: dict = {}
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
        mods = model.trainable_modules()
        if set(rckpt["model_state"].keys()) != set(mods.keys()):
            raise RuntimeError(
                f"Resume module keys mismatch: ckpt={sorted(rckpt['model_state'].keys())} "
                f"vs model={sorted(mods.keys())}"
            )
        for mname, mod in mods.items():
            mod.load_state_dict(rckpt["model_state"][mname], strict=True)
        optimizer.load_state_dict(rckpt["optimizer_state"])
        scheduler.load_state_dict(rckpt["scheduler_state"])
        scaler.load_state_dict(rckpt["scaler_state"])
        best_miou = float(rckpt["best_miou"])
        best_epoch = int(rckpt["best_epoch"])
        best_state = rckpt["best_state"]
        best_meta = rckpt.get("best_meta")
        best_eval_res = rckpt.get("best_eval_res")
        best_per_image_miou = rckpt.get("best_per_image_miou", {})
        best_per_image_bnd_miou = rckpt.get("best_per_image_bnd_miou", {})
        history = list(rckpt["history"])
        opt_steps_done = int(rckpt["opt_steps_done"])
        elapsed_prior = float(rckpt.get("elapsed_sec_prior", 0.0))
        start_epoch = int(rckpt["epoch"]) + 1
        # Unconditionally overwrite best checkpoint & sidecar meta from verified resume best_state
        # so pre-existing stale files in save_dir can NEVER mix into official eval or archival.
        if best_state is None:
            raise RuntimeError("Resume checkpoint has best_state=None; cannot guarantee consistent best weights.")
        atomic_torch_save(best_state, save_dir / "georecvit_links_best.pt")
        rebuilt_meta = {
            "config": asdict(model_cfg),
            "param_counts": param_info,
            "modules": sorted(best_state.keys()),
        }
        if best_meta:
            rebuilt_meta["extra"] = best_meta
        atomic_json_dump(rebuilt_meta, save_dir / "georecvit_links_best.json")
        restore_rng_state(rckpt["rng_state"])
        print(
            f"[outer] Resumed verified checkpoint from {args.resume_ckpt}: "
            f"completed_ep={start_epoch - 1}, opt_steps={opt_steps_done}, best_ep={best_epoch} ({best_miou:.2f}%)",
            flush=True,
        )

    t0 = time.time()
    for ep in range(start_epoch, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_acc = 0.0
        steps = 0

        for step_idx, batch in enumerate(tqdm(train_loader, desc=f"Outer-Ep {ep}/{epochs}"), start=1):
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(
                    images,
                    class_prompts=class_prompts,
                    num_rounds=num_rounds,
                    top_m_windows=top_m,
                )
                losses = criterion(
                    out["round_logits"],
                    masks,
                    active_masks_hi=out.get("active_masks_hi"),
                )
                loss = losses["loss"] / grad_accum

            scaler.scale(loss).backward()
            loss_acc += float(losses["loss"].item())
            steps += 1

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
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
            class_prompts,
            class_names,
            ignore_index,
            device,
            amp_dtype,
            use_amp,
            num_rounds,
            top_m,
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
            f"[outer] ep={ep}/{epochs} loss={rec['train_loss']:.4f} "
            f"{split_tag}={cur_miou:.2f} rounds={rec['val_per_round_mIoU']} "
            f"bnd={rec['boundary_per_round_mIoU']} "
            f"active_win={rec['active_window_per_round_mIoU']} ms={rec['avg_val_latency_ms']}",
            flush=True,
        )

        cur_state_cpu = {
            mname: {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
            for mname, mod in model.trainable_modules().items()
        }
        if cur_miou > best_miou:
            best_miou = cur_miou
            best_epoch = ep
            best_meta = dict(rec)
            best_state = {
                mname: {k: v.clone() for k, v in sd.items()}
                for mname, sd in cur_state_cpu.items()
            }
            best_eval_res = val_res
            best_per_image_miou = val_res["per_image_by_round_mIoU"]
            best_per_image_bnd_miou = val_res["per_image_by_round_bnd_mIoU"]
            save_georecvit_links(model, save_dir, tag="best", extra_meta=rec)
        save_georecvit_links(model, save_dir, tag="last", extra_meta=rec)
        atomic_json_dump(history, save_dir / "train_history.json")
        manifest_out = {
            **manifest,
            "best_epoch": best_epoch,
            "best_val_mIoU": best_miou,
            "per_image_by_round_mIoU": best_per_image_miou,
            "per_image_by_round_bnd_mIoU": best_per_image_bnd_miou,
        }
        atomic_json_dump(manifest_out, save_dir / "train_manifest.json")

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
                "best_per_image_miou": best_per_image_miou,
                "best_per_image_bnd_miou": best_per_image_bnd_miou,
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
                    "model_config": asdict(model_cfg),
                    "args": vars(args),
                },
                "source_version": source_version,
            }
            # Immutable per-epoch filename eliminates concurrent read/replace races
            atomic_save_resume_checkpoint(resume_payload, save_dir / f"resume_ep{ep}.pt")
        if args.stop_after_epoch > 0 and ep >= args.stop_after_epoch:
            print(f"[outer] Early stop after epoch {ep} (--stop_after_epoch={args.stop_after_epoch}).", flush=True)
            return

    final_official_val = best_eval_res
    best_ckpt = save_dir / "georecvit_links_best.pt"
    best_ckpt_sha256: str | None = None
    if dev_ds is not None:
        best_ckpt_sha256 = hashlib.sha256(best_ckpt.read_bytes()).hexdigest()
        load_georecvit_links(
            model,
            best_ckpt,
            strict=True,
            verify_expected_modules=True,
            verify_exact_subkeys=True,
        )
        final_official_val = evaluate(
            model,
            official_val_loader,
            class_prompts,
            class_names,
            ignore_index,
            device,
            amp_dtype,
            use_amp,
            num_rounds,
            top_m,
            desc_prefix="OfficialVal",
            collect_cm=True,
        )
        print(
            f"[outer] LOCKED BEST (ep={best_epoch}, dev={best_miou:.2f}%) -> "
            f"OFFICIAL VAL ({len(official_val_ds)} imgs): "
            f"mIoU={final_official_val['final']['mIoU']:.2f} "
            f"rounds={final_official_val['per_round_mIoU']} "
            f"bnd={final_official_val['boundary_per_round_mIoU']} "
            f"active_win={final_official_val['active_window_per_round_mIoU']} "
            f"ms={final_official_val['avg_val_latency_ms']}",
            flush=True,
        )
    elif best_ckpt.is_file():
        best_ckpt_sha256 = hashlib.sha256(best_ckpt.read_bytes()).hexdigest()

    assert final_official_val is not None
    summary = {
        "dataset": ds_cfg["name"],
        "expert_a": args.expert_a,
        "precision": args.precision,
        "seed": args.seed,
        "selection_split": select_split,
        "dev_val_fraction": float(args.dev_val_fraction),
        "model_config": asdict(model_cfg),
        "params": param_info,
        "active_r1_params": int(active_r1_params),
        "opt_steps_done": opt_steps_done,
        "best_epoch": best_epoch,
        "best_selection_mIoU": best_miou,
        "best_val_mIoU": float(final_official_val["final"]["mIoU"]),
        "checkpoint_best": str(best_ckpt),
        "best_ckpt_sha256": best_ckpt_sha256,
        "manifest": manifest,
        "history": history,
        "final_official_val": final_official_val,
        "val_sample_ids": final_official_val.get("sample_ids", []),
        "per_tile_cm": final_official_val.get("per_tile_cm", {}),
        "per_tile_bnd_cm": final_official_val.get("per_tile_bnd_cm", {}),
    }
    if dev_ds is not None:
        summary["dev_history"] = history
        summary["best_dev_mIoU"] = best_miou

    manifest_final = {
        **manifest,
        "best_epoch": best_epoch,
        "best_selection_mIoU": best_miou,
        "best_val_mIoU": float(final_official_val["final"]["mIoU"]),
        "per_image_by_round_mIoU": final_official_val["per_image_by_round_mIoU"],
        "per_image_by_round_bnd_mIoU": final_official_val["per_image_by_round_bnd_mIoU"],
        "val_sample_ids": final_official_val.get("sample_ids", []),
        "per_tile_cm": final_official_val.get("per_tile_cm", {}),
        "per_tile_bnd_cm": final_official_val.get("per_tile_bnd_cm", {}),
    }
    if dev_ds is not None:
        manifest_final["best_dev_mIoU"] = best_miou
        manifest_final["final_official_val_summary"] = {
            "final": final_official_val["final"],
            "per_round_mIoU": final_official_val["per_round_mIoU"],
            "boundary_per_round_mIoU": final_official_val["boundary_per_round_mIoU"],
            "active_window_per_round_mIoU": final_official_val["active_window_per_round_mIoU"],
            "avg_val_latency_ms": final_official_val["avg_val_latency_ms"],
        }
    atomic_json_dump(manifest_final, save_dir / "train_manifest.json")
    atomic_json_dump(summary, save_dir / "train_summary.json")

    if args.output_json:
        out_p = Path(args.output_json)
        atomic_json_dump(summary, out_p)
        print(f"[outer] Saved summary JSON to {out_p}", flush=True)

    print(
        f"[outer] Done! Best {select_split} mIoU = {best_miou:.2f}% | "
        f"Official val mIoU = {final_official_val['final']['mIoU']:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
