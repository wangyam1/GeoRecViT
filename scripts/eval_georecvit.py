#!/usr/bin/env python3
"""Comprehensive Evaluation & Test-Time Scaling Sweep for GeoRecViT.

Measures:
  1. Test-Time Recurrent Depth Scaling (`R = 1, 2, 3, ...`)
  2. Sparse Window Budget Pareto Curve (`M = 1, 3, 5, 9` out of 9 windows)
  3. Per-class IoU, mIoU, mF1, OA, and GPU wall-clock latency (ms/image).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F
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
    SegmentationMeter,
    build_dataset_manifest,
    compute_confusion_matrix,
    compute_per_image_miou,
    extract_boundary_mask,
    load_georecvit_links,
    load_georecvit_meta,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate GeoRecViT test-time scaling & sparse routing.")
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--expert_a", type=str, default="sam3", choices=["sam3", "sam2"])
    p.add_argument("--sam3_ckpt", type=str, default="")
    p.add_argument("--sam2_dir", type=str, default="")
    p.add_argument("--dinov3_dir", type=str, default="")
    p.add_argument("--links_ckpt", type=str, required=True)
    p.add_argument("--cache_dir", type=str, default="/content/georecvit_cache/datasets")
    p.add_argument("--rounds_list", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--windows_list", type=int, nargs="+", default=[1, 3, 5, 9])
    p.add_argument("--no_dinov3", action="store_true")
    p.add_argument("--no_inner_link", action="store_true", default=None, help="Explicitly disable SpatialInnerLink (overrides checkpoint metadata)")
    p.add_argument("--no_mid_injection", action="store_true", default=None, help="Explicitly disable mid-trunk SpatialOuterLink (auto-restored from checkpoint metadata if omitted)")
    p.add_argument("--no_direct_sat_readout", action="store_true", default=None, help="Explicitly disable direct F_sat readout skip (auto-restored from checkpoint metadata if omitted)")
    p.add_argument("--late_cap_channels", type=int, default=None, help="Capacity-matched late-fusion conv width (auto-restored from checkpoint metadata if omitted)")
    p.add_argument("--bidir_sat_recursion", action="store_true", default=None, help="Explicitly enable bidirectional A<->B recursion (auto-restored from checkpoint metadata if omitted)")
    p.add_argument("--decoder_only_recursion", action="store_true", default=None, help="Explicitly enable decoder-only recursion (auto-restored from checkpoint metadata if omitted)")
    p.add_argument("--disable_cspr", action="store_true", default=None, help="Explicitly disable CSPR in SparseResidualRefinementHead (auto-restored from checkpoint metadata if omitted)")
    p.add_argument("--save_per_tile_cm", dest="save_per_tile_cm", action="store_true", default=True, help="Save integer [C, C] confusion matrices per tile for cluster/tile bootstrap (default: True)")
    p.add_argument("--no_save_per_tile_cm", dest="save_per_tile_cm", action="store_false", help="Disable saving per-tile confusion matrices")
    p.add_argument("--strict_ckpt_modules", dest="strict_ckpt_modules", action="store_true", default=None, help="Fail if any active trainable module is missing from checkpoint (default: True when sibling .json meta exists)")
    p.add_argument("--no_strict_ckpt_modules", dest="strict_ckpt_modules", action="store_false", help="Allow missing active trainable modules when loading checkpoint")
    p.add_argument("--dinov3_split_layer", type=int, default=18)
    p.add_argument("--detr_every_round", action="store_true")
    p.add_argument("--class_chunk_size", type=int, default=2)
    p.add_argument("--max_val_samples", type=int, default=-1)
    p.add_argument("--tta", action="store_true", help="Enable D4 horizontal/vertical flip TTA")
    p.add_argument("--precision", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--output_json", type=str, default="results/eval_georecvit_sweep.json")
    return p.parse_args()


def resolve_eval_arch_flags(
    args: argparse.Namespace,
    m_cfg: Dict[str, Any],
    ckpt_meta: Optional[Dict[str, Any]],
) -> Dict[str, bool]:
    """Resolve architecture flags from sibling checkpoint `.json` metadata with explicit CLI overrides."""
    meta_cfg = ckpt_meta.get("config", {}) if isinstance(ckpt_meta, dict) else {}
    meta_modules = ckpt_meta.get("modules", []) if isinstance(ckpt_meta, dict) else []

    if args.no_inner_link is True:
        use_inner_link = False
    elif "use_inner_link" in meta_cfg:
        use_inner_link = bool(meta_cfg["use_inner_link"])
    elif meta_modules:
        use_inner_link = "inner_link" in meta_modules
    else:
        use_inner_link = bool(m_cfg.get("use_inner_link", True))

    if args.decoder_only_recursion is True:
        decoder_only_recursion = True
    elif "decoder_only_recursion" in meta_cfg:
        decoder_only_recursion = bool(meta_cfg["decoder_only_recursion"])
    else:
        decoder_only_recursion = False

    if args.bidir_sat_recursion is True:
        bidir_sat_recursion = True
    elif "bidir_sat_recursion" in meta_cfg:
        bidir_sat_recursion = bool(meta_cfg["bidir_sat_recursion"])
    else:
        bidir_sat_recursion = False
    if decoder_only_recursion:
        bidir_sat_recursion = False

    if args.disable_cspr is True:
        disable_cspr = True
    elif "disable_cspr" in meta_cfg:
        disable_cspr = bool(meta_cfg["disable_cspr"])
    else:
        disable_cspr = False

    if getattr(args, "no_mid_injection", None) is True:
        use_mid_injection = False
    elif "use_mid_injection" in meta_cfg:
        use_mid_injection = bool(meta_cfg["use_mid_injection"])
    else:
        use_mid_injection = True

    if getattr(args, "no_direct_sat_readout", None) is True:
        use_direct_sat_readout = False
    elif "use_direct_sat_readout" in meta_cfg:
        use_direct_sat_readout = bool(meta_cfg["use_direct_sat_readout"])
    else:
        use_direct_sat_readout = True

    if getattr(args, "late_cap_channels", None) is not None:
        late_cap_channels = int(args.late_cap_channels)
    elif "late_cap_channels" in meta_cfg:
        late_cap_channels = int(meta_cfg["late_cap_channels"])
    else:
        late_cap_channels = 0

    strict_ckpt_modules = (
        bool(args.strict_ckpt_modules)
        if args.strict_ckpt_modules is not None
        else (ckpt_meta is not None)
    )

    return {
        "use_inner_link": use_inner_link,
        "use_mid_injection": use_mid_injection,
        "use_direct_sat_readout": use_direct_sat_readout,
        "late_cap_channels": late_cap_channels,
        "bidir_sat_recursion": bidir_sat_recursion,
        "decoder_only_recursion": decoder_only_recursion,
        "disable_cspr": disable_cspr,
        "strict_ckpt_modules": strict_ckpt_modules,
    }


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    ds_cfg = cfg["dataset"]
    m_cfg = cfg["model"]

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
            class_chunk_size=args.class_chunk_size,
        )
    use_dinov3 = (not args.no_dinov3) and bool(m_cfg.get("use_dinov3", True)) and bool(args.dinov3_dir)
    dinov3 = (
        DINOv3Expert(
            model_path=args.dinov3_dir,
            input_size=int(ds_cfg.get("dinov3_resolution", 512)),
            target_grid_hw=sam3_wrapper.grid_hw,
            split_layer_idx=int(args.dinov3_split_layer),
            use_grad_checkpoint=False,
            dtype=amp_dtype if use_amp else torch.float32,
        )
        if use_dinov3
        else None
    )
    ckpt_meta = load_georecvit_meta(args.links_ckpt)
    resolved = resolve_eval_arch_flags(args, m_cfg, ckpt_meta)
    max_r = max(args.rounds_list)

    model_cfg = GeoRecViTConfig(
        num_classes=int(ds_cfg["num_classes"]),
        pe_dim=sam3_wrapper.embed_dim,
        sat_dim=dinov3.embed_dim if dinov3 is not None else 1024,
        decoder_dim=sam3_wrapper.d_model,
        window_size=sam3_wrapper.window_size,
        num_recursive_rounds=max_r,
        sparse_top_windows=int(m_cfg.get("sparse_top_windows", 3)),
        use_sam3_detr=bool(getattr(sam3_wrapper, "has_detr", True)) and bool(m_cfg.get("use_sam3_detr", True)),
        detr_round1_only=(not args.detr_every_round) and bool(m_cfg.get("detr_round1_only", True)),
        use_dinov3=use_dinov3,
        use_inner_link=resolved["use_inner_link"],
        use_mid_injection=resolved["use_mid_injection"],
        use_direct_sat_readout=resolved["use_direct_sat_readout"],
        late_cap_channels=resolved["late_cap_channels"],
        use_feedback_loop=(max_r > 1),
        bidir_sat_recursion=resolved["bidir_sat_recursion"],
        decoder_only_recursion=resolved["decoder_only_recursion"],
        disable_cspr=resolved["disable_cspr"],
    )
    model = GeoRecViT(sam3_wrapper, dinov3, model_cfg).to(device)
    ckpt_state_keys = sorted(torch.load(args.links_ckpt, map_location="cpu", weights_only=True).keys())
    loaded = load_georecvit_links(
        model,
        args.links_ckpt,
        strict=False,
        verify_expected_modules=resolved["strict_ckpt_modules"],
        verify_exact_subkeys=resolved["strict_ckpt_modules"],
    )
    expected_modules = sorted(model.trainable_modules().keys())
    missing_modules = [m for m in expected_modules if m not in loaded]
    unexpected_ckpt_modules = [m for m in ckpt_state_keys if m not in expected_modules]
    ckpt_load_report = {
        "links_ckpt": str(args.links_ckpt),
        "meta_found": ckpt_meta is not None,
        "strict_ckpt_modules": resolved["strict_ckpt_modules"],
        "expected_modules": expected_modules,
        "loaded_modules": sorted(loaded.keys()),
        "missing_modules": missing_modules,
        "unexpected_ckpt_modules": unexpected_ckpt_modules,
        "module_key_details": loaded,
    }
    print(f"[eval] Resolved GeoRecViTConfig: {asdict(model_cfg)}", flush=True)
    print(
        f"[eval] Loaded modules ({len(loaded)}/{len(expected_modules)}): "
        f"{ckpt_load_report['loaded_modules']} | missing={missing_modules}",
        flush=True,
    )
    model.eval()

    _, val_ds = build_rs_datasets(
        cfg,
        cache_dir=args.cache_dir,
        max_train_samples=4,
        max_val_samples=(args.max_val_samples if args.max_val_samples > 0 else None),
        allow_val_fallback=True,
    )
    loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    class_prompts = ds_cfg["class_prompts"]
    class_names = ds_cfg["class_names"]
    ignore_index = int(ds_cfg.get("ignore_index", 255))

    n_wy = sam3_wrapper.grid_hw[0] // sam3_wrapper.window_size
    n_wx = sam3_wrapper.grid_hw[1] // sam3_wrapper.window_size
    num_windows = n_wy * n_wx
    manifest = build_dataset_manifest(
        None,
        val_ds,
        extra={
            "dataset": ds_cfg["name"],
            "precision": args.precision,
            "expert_a": args.expert_a,
            "num_windows": num_windows,
            "grid_hw": [int(n_wy), int(n_wx)],
            "tta": bool(args.tta),
            "links_ckpt": args.links_ckpt,
            "resolved_config": asdict(model_cfg),
        },
        assert_no_overlap=False,
        include_all_ids=True,
    )

    results = {
        "dataset": ds_cfg["name"],
        "resolved_config": asdict(model_cfg),
        "checkpoint_load_report": ckpt_load_report,
        "manifest": manifest,
        "params": model.count_parameters(),
        "sweeps": [],
    }

    for top_m in args.windows_list:
        eff_m = max(1, min(int(top_m), num_windows))
        meters = {r: SegmentationMeter(len(class_names), class_names, ignore_index) for r in args.rounds_list}
        boundary_meters = {r: SegmentationMeter(len(class_names), class_names, ignore_index) for r in args.rounds_list}
        active_meters = {r: SegmentationMeter(len(class_names), class_names, ignore_index) for r in args.rounds_list}
        per_img_miou = {r: [] for r in args.rounds_list}
        per_img_bnd_miou = {r: [] for r in args.rounds_list}
        per_tile_cm = {r: [] for r in args.rounds_list}
        per_tile_bnd_cm = {r: [] for r in args.rounds_list}
        sample_ids: list[str] = []
        t_total = 0.0
        n_img = 0

        with torch.inference_mode():
            for batch in tqdm(loader, desc=f"Sweep(M={eff_m}/{num_windows},R_max={max_r})"):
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
                        num_rounds=max_r,
                        top_m_windows=top_m,
                    )
                    if args.tta:
                        out_h = model(
                            torch.flip(images, dims=[-1]),
                            class_prompts=class_prompts,
                            num_rounds=max_r,
                            top_m_windows=top_m,
                        )
                        out_v = model(
                            torch.flip(images, dims=[-2]),
                            class_prompts=class_prompts,
                            num_rounds=max_r,
                            top_m_windows=top_m,
                        )
                        out["round_logits"] = [
                            (
                                out["round_logits"][idx].float()
                                + torch.flip(out_h["round_logits"][idx].float(), dims=[-1])
                                + torch.flip(out_v["round_logits"][idx].float(), dims=[-2])
                            )
                            / 3.0
                            for idx in range(len(out["round_logits"]))
                        ]
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_total += time.perf_counter() - t0
                n_img += images.shape[0]

                bmask = extract_boundary_mask(masks, ignore_index=ignore_index, radius=4)
                boundary_targets = torch.where(bmask, masks, torch.full_like(masks, ignore_index))

                union_active = None
                if out.get("active_masks_hi"):
                    u = torch.stack(out["active_masks_hi"], dim=0).amax(dim=0)
                    u_up = F.interpolate(u, size=masks.shape[-2:], mode="nearest").squeeze(1) > 0.5
                    union_active = torch.where(u_up, masks, torch.full_like(masks, ignore_index))

                for r in args.rounds_list:
                    lg = out["round_logits"][r - 1]
                    lg_up = F.interpolate(
                        lg.float(), size=masks.shape[-2:], mode="bilinear", align_corners=False
                    )
                    pred = lg_up.argmax(dim=1)
                    meters[r].update(pred, masks)
                    boundary_meters[r].update(pred, boundary_targets)
                    if union_active is not None:
                        active_meters[r].update(pred, union_active)
                    for b in range(pred.shape[0]):
                        per_img_miou[r].append(
                            compute_per_image_miou(pred[b], masks[b], len(class_names), ignore_index)
                        )
                        per_img_bnd_miou[r].append(
                            compute_per_image_miou(pred[b], boundary_targets[b], len(class_names), ignore_index)
                        )
                        if args.save_per_tile_cm:
                            per_tile_cm[r].append(
                                compute_confusion_matrix(pred[b], masks[b], len(class_names), ignore_index)
                            )
                            per_tile_bnd_cm[r].append(
                                compute_confusion_matrix(pred[b], boundary_targets[b], len(class_names), ignore_index)
                            )

        entry = {
            "top_m_windows": top_m,
            "num_windows": num_windows,
            "active_window_ratio": round(eff_m / float(num_windows), 4),
            "avg_latency_ms_at_max_R": round(1000.0 * t_total / max(n_img, 1), 2),
            "by_round": {f"R={r}": meters[r].compute() for r in args.rounds_list},
            "boundary_by_round_mIoU": {f"R={r}": boundary_meters[r].compute()["mIoU"] for r in args.rounds_list},
            "active_window_by_round_mIoU": {f"R={r}": active_meters[r].compute()["mIoU"] for r in args.rounds_list},
            "sample_ids": sample_ids,
            "per_image_by_round_mIoU": {f"R={r}": per_img_miou[r] for r in args.rounds_list},
            "per_image_by_round_bnd_mIoU": {f"R={r}": per_img_bnd_miou[r] for r in args.rounds_list},
        }
        if args.save_per_tile_cm:
            entry["per_tile_cm"] = {f"R={r}": per_tile_cm[r] for r in args.rounds_list}
            entry["per_tile_bnd_cm"] = {f"R={r}": per_tile_bnd_cm[r] for r in args.rounds_list}
        results["sweeps"].append(entry)
        summary_entry = {
            k: v for k, v in entry.items()
            if k not in (
                "sample_ids",
                "per_image_by_round_mIoU",
                "per_image_by_round_bnd_mIoU",
                "per_tile_cm",
                "per_tile_bnd_cm",
            )
        }
        print(json.dumps(summary_entry, indent=2), flush=True)

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[eval] Saved sweep results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
