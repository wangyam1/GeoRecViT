#!/usr/bin/env python3
"""Stage 1: Inner-Loop Manifold Alignment Warm-Start (cf. RecursiveMAS `train_inner.py`).

Freezes BOTH SAM 3 PE-ViT and DINOv3-SAT-493M, and trains ONLY `sat_outer_link` +
`inner_link` with Cosine + MSE manifold alignment loss so heterogeneous satellite
features enter SAM 3's frozen `blocks[24:32]` strictly in-distribution.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from georecvit.data import build_rs_datasets, load_yaml_config
from georecvit.models import (
    DINOv3Expert,
    GeoRecViT,
    GeoRecViTConfig,
    SAM2RecursiveBackbone,
    SAM3RecursiveBackbone,
)
from georecvit.utils import (
    build_dataset_manifest,
    save_georecvit_links,
    split_train_dev_dataset,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 1: Inner-Loop manifold warm-start for GeoRecViT.")
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--expert_a", type=str, default="sam3", choices=["sam3", "sam2"])
    p.add_argument("--sam3_ckpt", type=str, default="")
    p.add_argument("--sam2_dir", type=str, default="")
    p.add_argument("--dinov3_dir", type=str, required=True)
    p.add_argument("--cache_dir", type=str, default="/content/georecvit_cache/datasets")
    p.add_argument("--save_dir", type=str, default="/content/georecvit_cache/checkpoints/inner")
    p.add_argument("--output_json", type=str, default="", help="Optional explicit path for Stage-1 manifest JSON")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--max_samples", "--max_train_samples", dest="max_samples", type=int, default=None)
    p.add_argument("--dev_val_fraction", type=float, default=0.0, help="If >0, exclude deterministic internal dev split from Stage-1 training to prevent unlabeled dev leakage")
    p.add_argument("--dev_split_seed", type=int, default=None, help="Optional fixed seed for train/dev split (defaults to --seed)")
    p.add_argument("--precision", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    cfg = load_yaml_config(args.config)
    ds_cfg = cfg["dataset"]
    m_cfg = cfg["model"]
    t_cfg = cfg["train_inner"]

    epochs = args.epochs or int(t_cfg["epochs"])
    batch_size = args.batch_size or int(t_cfg["batch_size"])
    lr = args.lr or float(t_cfg["lr"])
    max_samples = args.max_samples if args.max_samples is not None else int(t_cfg.get("max_samples", 800))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.precision]
    use_amp = device.type == "cuda" and args.precision != "fp32"

    if args.expert_a == "sam2":
        sam3_wrapper = SAM2RecursiveBackbone.from_pretrained(
            model_path=args.sam2_dir,
            resolution=1024,
            use_grad_checkpoint=False,
            dtype=amp_dtype if use_amp else torch.float32,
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
            for mod in sam3_model.backbone.modules():
                if isinstance(mod, (torch.nn.Linear, torch.nn.Conv2d, torch.nn.ConvTranspose2d, torch.nn.Embedding)):
                    mod.to(dtype=amp_dtype)
        sam3_wrapper = SAM3RecursiveBackbone(
            sam3_model=sam3_model,
            split_block_idx=int(m_cfg.get("split_block_idx", 24)),
            resolution=int(ds_cfg.get("sam3_resolution", 1008)),
            use_grad_checkpoint=False,
        )
    dinov3 = DINOv3Expert(
        model_path=args.dinov3_dir,
        input_size=int(ds_cfg.get("dinov3_resolution", 512)),
        target_grid_hw=sam3_wrapper.grid_hw,
        dtype=amp_dtype if use_amp else torch.float32,
    )

    model_cfg = GeoRecViTConfig(
        num_classes=int(ds_cfg["num_classes"]),
        pe_dim=sam3_wrapper.embed_dim,
        sat_dim=dinov3.embed_dim,
        decoder_dim=sam3_wrapper.d_model,
        window_size=sam3_wrapper.window_size,
        num_recursive_rounds=int(m_cfg.get("num_recursive_rounds", 3)),
        sparse_top_windows=int(m_cfg.get("sparse_top_windows", 3)),
        use_sam3_detr=bool(getattr(sam3_wrapper, "has_detr", True)) and bool(m_cfg.get("use_sam3_detr", True)),
        use_dinov3=True,
        use_inner_link=True,
        use_feedback_loop=True,
    )
    model = GeoRecViT(sam3_wrapper, dinov3, model_cfg).to(device)
    model.train()

    inner_params = []
    if model.sat_outer_link is not None:
        inner_params.extend(model.sat_outer_link.parameters())
    if model.inner_link is not None:
        inner_params.extend(model.inner_link.parameters())

    print(f"[inner] Param summary: {model.count_parameters()}", flush=True)
    optimizer = torch.optim.AdamW(
        inner_params, lr=lr, weight_decay=float(t_cfg.get("weight_decay", 0.01)), betas=(0.9, 0.95)
    )

    full_train_ds, val_ds = build_rs_datasets(
        cfg,
        cache_dir=args.cache_dir,
        max_train_samples=(max_samples if max_samples > 0 else None),
        max_val_samples=None,
    )
    dev_ds = None
    if args.dev_val_fraction > 0.0:
        dev_seed = args.seed if args.dev_split_seed is None else int(args.dev_split_seed)
        train_ds, dev_ds = split_train_dev_dataset(
            full_train_ds,
            dev_fraction=args.dev_val_fraction,
            seed=dev_seed,
        )
        print(
            f"[inner] Excluding internal dev split (frac={args.dev_val_fraction}, seed={dev_seed}): "
            f"train={len(train_ds)}, dev_excluded={len(dev_ds)}, official_val={len(val_ds)}",
            flush=True,
        )
    else:
        train_ds = full_train_ds
    manifest = build_dataset_manifest(
        train_ds,
        val_ds,
        dev_ds=dev_ds,
        extra={
            "dataset": ds_cfg["name"],
            "expert_a": args.expert_a,
            "precision": args.precision,
            "seed": args.seed,
            "dev_val_fraction": float(args.dev_val_fraction),
            "args": vars(args),
            "trainable_params": sum(p.numel() for p in inner_params),
            "param_counts": model.count_parameters(),
            "epochs": epochs,
        },
        assert_no_overlap=True,
        include_all_ids=True,
    )
    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        drop_last=(len(train_ds) >= batch_size),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs * len(loader)))
    scaler = torch.amp.GradScaler("cuda", enabled=(args.precision == "fp16" and device.type == "cuda"))

    t0 = time.time()
    avg_loss = 0.0
    loss_history = []
    for ep in range(1, epochs + 1):
        loss_sum = 0.0
        for batch in tqdm(loader, desc=f"Inner-Epoch {ep}/{epochs}"):
            images = batch["image"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model.forward_inner_alignment(
                    images,
                    cos_weight=float(t_cfg.get("cos_weight", 1.0)),
                    mse_weight=float(t_cfg.get("mse_weight", 0.1)),
                )
                loss = out["loss"]
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(inner_params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += float(loss.item())

        avg_loss = loss_sum / max(len(loader), 1)
        elapsed_sec = round(time.time() - t0, 2)
        loss_history.append({"epoch": ep, "avg_loss": round(avg_loss, 6), "elapsed_sec": elapsed_sec})
        print(
            f"[inner] epoch={ep}/{epochs} avg_loss={avg_loss:.4f} elapsed={elapsed_sec:.1f}s",
            flush=True,
        )

    ckpt_path = save_georecvit_links(
        model,
        output_dir=args.save_dir,
        tag="inner_warmstart",
        extra_meta={
            "dataset": ds_cfg["name"],
            "epochs": epochs,
            "final_loss": avg_loss,
            "train_samples": manifest["train_samples"],
            "train_ids_sha256": manifest["train_ids_sha256"],
        },
    )
    manifest["loss_history"] = loss_history
    manifest["final_loss"] = round(avg_loss, 6)
    manifest["checkpoint_path"] = str(ckpt_path)
    manifest_path = Path(args.save_dir) / "stage1_inner_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        print(f"[inner] Saved Stage-1 manifest copy to {out_p}", flush=True)
    print(f"[inner] Saved inner warm-start checkpoint to {ckpt_path}", flush=True)
    print(f"[inner] Saved Stage-1 manifest to {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
