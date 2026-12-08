#!/usr/bin/env python3
"""Package C: Locked s42 qualitative mask & CM-verified panel exporter (inference-only).

Selects deterministic pre-locked tiles by SHA-256 order of raw official-val sample_id:
  - LoveDA Urban: Val/Urban/images_png/3555.png (idx 41)
  - LoveDA Rural: Val/Rural/images_png/2585.png (idx 740)
  - OpenEarthMap: val:366 (idx 366)

For every model and round, recomputes global and 4px boundary confusion matrices directly
from the predicted mask and asserts exact cell-by-cell equality against the published
locked Track-B JSON before writing the verified `.npz` + `.json` provenance bundle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from georecvit.data import build_rs_datasets, load_yaml_config
from georecvit.models import (
    DINOv3Expert,
    DINOv3MultiLayerFPNSegmenter,
    DINOv3OnlySegmenter,
    GeoRecViT,
    GeoRecViTConfig,
    SAM2RecursiveBackbone,
)
from georecvit.utils import (
    assert_expected_norm_buffers,
    atomic_json_dump,
    compute_confusion_matrix,
    extract_boundary_mask,
    load_georecvit_links,
)

EXPECTED_TARGETS = {
    "loveda": [
        {"stratum": "urban", "sample_id": "Val/Urban/images_png/3555.png"},
        {"stratum": "rural", "sample_id": "Val/Rural/images_png/2585.png"},
    ],
    "openearthmap": [
        {"stratum": "all", "sample_id": "val:366"},
    ],
}


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def select_first_by_sha256(sample_ids: List[str], predicate=None) -> tuple[int, str, str]:
    cands = [
        (sha256_str(sid), idx, sid)
        for idx, sid in enumerate(sample_ids)
        if (predicate is None or predicate(sid))
    ]
    cands.sort(key=lambda x: x[0])
    h, idx, sid = cands[0]
    return idx, sid, h


def load_dino_non_backbone_strict(model: torch.nn.Module, ckpt_path: Path) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = ckpt["decoder"] if isinstance(ckpt, dict) and "decoder" in ckpt else ckpt
    expected = {k for k in model.state_dict().keys() if not k.startswith("dinov3_expert.")}
    got = set(state.keys())
    if expected != got:
        raise RuntimeError(
            f"Strict DINOv3 checkpoint mismatch for '{ckpt_path}': "
            f"missing={sorted(expected - got)}, unexpected={sorted(got - expected)}"
        )
    res = model.load_state_dict(state, strict=False)
    bad_missing = [k for k in res.missing_keys if not k.startswith("dinov3_expert.")]
    if bad_missing or res.unexpected_keys:
        raise RuntimeError(f"Unexpected/missing keys loading '{ckpt_path}': {bad_missing}, {res.unexpected_keys}")


def _miou_from_cm(cm: np.ndarray) -> float:
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = tp + fp + fn
    valid = denom > 0
    return float(100.0 * np.mean(tp[valid] / denom[valid])) if valid.any() else 0.0


def verify_and_pack_sample(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    num_classes: int,
    ignore_index: int,
    locked_json_path: Path,
    sample_id: str,
    round_key: str,
) -> Dict[str, Any]:
    d = json.load(open(locked_json_path))
    fv = d["final_official_val"]
    sids = fv["sample_ids"]
    idx = sids.index(sample_id)
    ref_g = np.asarray(fv["per_tile_cm"][round_key][idx], dtype=np.int64)
    ref_b = np.asarray(fv["per_tile_bnd_cm"][round_key][idx], dtype=np.int64)

    pred_t = torch.from_numpy(pred_mask.astype(np.int64))
    gt_t = torch.from_numpy(gt_mask.astype(np.int64))
    bmask = extract_boundary_mask(gt_t.unsqueeze(0), ignore_index=ignore_index, radius=4).squeeze(0)
    bgt = torch.where(bmask, gt_t, torch.full_like(gt_t, ignore_index))

    got_g = np.asarray(compute_confusion_matrix(pred_t, gt_t, num_classes, ignore_index), dtype=np.int64)
    got_b = np.asarray(compute_confusion_matrix(pred_t, bgt, num_classes, ignore_index), dtype=np.int64)

    if not np.array_equal(got_g, ref_g):
        diff = int(np.abs(got_g - ref_g).sum())
        raise RuntimeError(
            f"Global CM cell-by-cell mismatch for {locked_json_path.name} [{sample_id} {round_key}]: L1 diff={diff}"
        )
    if not np.array_equal(got_b, ref_b):
        diff = int(np.abs(got_b - ref_b).sum())
        raise RuntimeError(
            f"Boundary CM cell-by-cell mismatch for {locked_json_path.name} [{sample_id} {round_key}]: L1 diff={diff}"
        )
    return {
        "tile_idx": idx,
        "sample_id": sample_id,
        "round": round_key,
        "locked_json": locked_json_path.name,
        "tile_miou": round(_miou_from_cm(got_g), 4),
        "tile_bnd_miou": round(_miou_from_cm(got_b), 4),
        "global_cm_exact_match": True,
        "bnd_cm_exact_match": True,
        "correct_px": int(np.trace(got_g)),
        "bnd_correct_px": int(np.trace(got_b)),
    }


@torch.no_grad()
def run_dataset(
    dataset: str,
    repo_dir: Path,
    cache_dir: Path,
    ckpt_root: Path,
    results_dir: Path,
    out_dir: Path,
    include_refinement: bool = True,
) -> Dict[str, Any]:
    cfg_path = repo_dir / "configs" / f"{dataset}.yaml"
    cfg = load_yaml_config(cfg_path)
    if dataset == "loveda":
        cfg["dataset"]["local_root"] = str(cache_dir / "datasets" / "loveda")
    ds_cfg = cfg["dataset"]
    num_classes = int(ds_cfg["num_classes"])
    ignore_index = int(ds_cfg.get("ignore_index", 255))
    class_prompts = ds_cfg["class_prompts"]

    _, official_val_ds = build_rs_datasets(cfg, cache_dir=str(cache_dir / "datasets"))
    sample_ids = list(official_val_ds.sample_ids)

    targets = []
    if dataset == "loveda":
        for strat, pred in [("urban", lambda s: "Urban" in s or "urban" in s), ("rural", lambda s: "Rural" in s or "rural" in s)]:
            idx, sid, h = select_first_by_sha256(sample_ids, pred)
            targets.append({"stratum": strat, "idx": idx, "sample_id": sid, "sha256": h})
    else:
        idx, sid, h = select_first_by_sha256(sample_ids)
        targets.append({"stratum": "all", "idx": idx, "sample_id": sid, "sha256": h})

    for got, exp in zip(targets, EXPECTED_TARGETS[dataset]):
        assert got["sample_id"] == exp["sample_id"], f"Target mismatch: {got} vs {exp}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    use_amp = device.type == "cuda"

    dino_dir = str(cache_dir / "weights" / "dinov3-vitl16-pretrain-sat493m")
    sam2_dir = str(cache_dir / "weights" / "sam2.1-hiera-large")

    # Fetch raw RGB & GT once
    samples = []
    for t in targets:
        item = official_val_ds[t["idx"]]
        assert item["sample_id"] == t["sample_id"]
        rgb_u8 = np.clip(np.round(item["image"].permute(1, 2, 0).numpy() * 255.0), 0, 255).astype(np.uint8)
        gt_u8 = item["mask"].numpy().astype(np.uint8)
        samples.append({**t, "tensor": item["image"].unsqueeze(0), "gt": gt_u8, "rgb": rgb_u8})

    if dataset == "loveda":
        specs = {
            "d512": (ckpt_root / "w3_loveda_full_s42_dinov3_cap_h368" / "dinov3_only_best.pt", results_dir / "w3_loveda_full_s42_dinov3_cap_h368_val1669.json"),
            "mlfpn": (ckpt_root / "g1_loveda_full_s42_dino1024_mlfpn_h256" / "dinov3_only_best.pt", results_dir / "g1_loveda_full_s42_dino1024_mlfpn_h256_r1_val1669.json"),
            "full": (ckpt_root / "w3_loveda_full_s42_sam2_s2a" / "georecvit_links_best.pt", results_dir / "w3_loveda_full_s42_sam2_s2a_r1_val1669.json"),
            "cached": (ckpt_root / "w4_loveda_full_s42_sam2_dec" / "georecvit_links_best.pt", results_dir / "w4_loveda_full_s42_sam2_dec_s2b_r3m5_val1669.json"),
            "bidir": (ckpt_root / "w3_loveda_full_s42_sam2_s2b" / "georecvit_links_best.pt", results_dir / "w3_loveda_full_s42_sam2_s2b_r3m5_val1669.json"),
        }
    else:
        specs = {
            "d512": (ckpt_root / "w4_oem_full_s42_dinov3_cap_h368" / "dinov3_only_best.pt", results_dir / "w4_oem_full_s42_dinov3_cap_h368_val500.json"),
            "mlfpn": (ckpt_root / "g1_oem_full_s42_dino1024_mlfpn_h256" / "dinov3_only_best.pt", results_dir / "g1_oem_full_s42_dino1024_mlfpn_h256_r1_val500.json"),
            "full": (ckpt_root / "w4_oem_full_s42_sam2_r1" / "georecvit_links_best.pt", results_dir / "w4_oem_full_s42_sam2_r1_val500.json"),
        }

    arrays: Dict[str, np.ndarray] = {}
    provenance: Dict[str, Any] = {"dataset": dataset, "targets": targets, "verifications": {}}
    for s in samples:
        key_base = f"{dataset}_{s['stratum']}"
        arrays[f"{key_base}_rgb"] = s["rgb"]
        arrays[f"{key_base}_gt"] = s["gt"]

    # 1) D512 (512^2 ASPP h=368, target_grid 72^2, out_size=288)
    d512_exp = DINOv3Expert(dino_dir, input_size=512, target_grid_hw=(72, 72), split_layer_idx=18, use_grad_checkpoint=False, dtype=amp_dtype)
    assert_expected_norm_buffers(dinov3=d512_exp)
    m_d512 = DINOv3OnlySegmenter(d512_exp, num_classes=num_classes, hidden_dim=368, out_size=288, num_rounds=1, top_m_windows=3).to(device).eval()
    load_dino_non_backbone_strict(m_d512, specs["d512"][0])
    for s in samples:
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            lg = m_d512(s["tensor"].to(device), num_rounds=1, top_m_windows=3)["round_logits"][0]
        pred = F.interpolate(lg.float(), size=s["gt"].shape, mode="bilinear", align_corners=False).argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
        key = f"{dataset}_{s['stratum']}_d512_r1"
        arrays[key] = pred
        provenance["verifications"][key] = verify_and_pack_sample(pred, s["gt"], num_classes, ignore_index, specs["d512"][1], s["sample_id"], "R=1")
    del m_d512, d512_exp
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2) D1024-ML-FPN (1024^2 ML-FPN h=256, target_grid 64^2, out_size=288)
    d1024_exp = DINOv3Expert(dino_dir, input_size=1024, target_grid_hw=(64, 64), split_layer_idx=18, use_grad_checkpoint=False, dtype=amp_dtype)
    assert_expected_norm_buffers(dinov3=d1024_exp)
    m_fpn = DINOv3MultiLayerFPNSegmenter(d1024_exp, num_classes=num_classes, hidden_dim=256, out_size=288).to(device).eval()
    load_dino_non_backbone_strict(m_fpn, specs["mlfpn"][0])
    for s in samples:
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            lg = m_fpn(s["tensor"].to(device), num_rounds=1, top_m_windows=3)["round_logits"][0]
        pred = F.interpolate(lg.float(), size=s["gt"].shape, mode="bilinear", align_corners=False).argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
        key = f"{dataset}_{s['stratum']}_mlfpn_r1"
        arrays[key] = pred
        provenance["verifications"][key] = verify_and_pack_sample(pred, s["gt"], num_classes, ignore_index, specs["mlfpn"][1], s["sample_id"], "R=1")
    del m_fpn, d1024_exp
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3) SAM 2.1 + DINOv3-SAT (512^2) Full R=1 (and LoveDA Cached/Bidir R=1, R=3)
    sam2 = SAM2RecursiveBackbone.from_pretrained(sam2_dir, resolution=1024, use_grad_checkpoint=False, dtype=amp_dtype, input_bottleneck_res=0)
    dino512 = DINOv3Expert(dino_dir, input_size=512, target_grid_hw=sam2.grid_hw, split_layer_idx=18, use_grad_checkpoint=False, dtype=amp_dtype)
    assert_expected_norm_buffers(dinov3=dino512, sam2=sam2)

    dual_jobs = [("full", 1, 5, False, False)]
    if dataset == "loveda" and include_refinement:
        dual_jobs.extend([
            ("cached", 3, 5, True, False),
            ("bidir", 3, 5, False, True),
        ])

    for tag, n_rounds, top_m, dec_only, bidir in dual_jobs:
        mcfg = GeoRecViTConfig(
            num_classes=num_classes,
            pe_dim=sam2.embed_dim,
            sat_dim=dino512.embed_dim,
            decoder_dim=sam2.d_model,
            window_size=sam2.window_size,
            num_recursive_rounds=n_rounds,
            sparse_top_windows=top_m,
            use_sam3_detr=False,
            detr_round1_only=True,
            use_dinov3=True,
            use_inner_link=True,
            use_feedback_loop=(n_rounds > 1),
            bidir_sat_recursion=bidir,
            decoder_only_recursion=dec_only,
            disable_cspr=False,
            use_mid_injection=True,
            use_direct_sat_readout=True,
        )
        m_dual = GeoRecViT(sam2, dino512, mcfg).to(device).eval()
        load_georecvit_links(
            m_dual,
            specs[tag][0],
            strict=True,
            verify_expected_modules=True,
            verify_exact_subkeys=True,
        )
        for s in samples:
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = m_dual(s["tensor"].to(device), class_prompts=class_prompts, num_rounds=n_rounds, top_m_windows=top_m)
            for r_idx, rk in ([(0, "R=1")] if n_rounds == 1 else [(0, "R=1"), (2, "R=3")]):
                lg = out["round_logits"][r_idx]
                pred = F.interpolate(lg.float(), size=s["gt"].shape, mode="bilinear", align_corners=False).argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
                key = f"{dataset}_{s['stratum']}_{tag}_{rk.lower().replace('=', '')}"
                arrays[key] = pred
                provenance["verifications"][key] = verify_and_pack_sample(pred, s["gt"], num_classes, ignore_index, specs[tag][1], s["sample_id"], rk)
            if n_rounds > 1 and out.get("active_masks_hi"):
                u = torch.stack(out["active_masks_hi"], dim=0).amax(dim=0)
                u_up = (F.interpolate(u.float(), size=s["gt"].shape, mode="nearest")[0, 0] > 0.5).cpu().numpy().astype(np.uint8)
                arrays[f"{dataset}_{s['stratum']}_{tag}_active_union"] = u_up
        del m_dual
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"locked_qual_{dataset}_s42.npz"
    np.savez_compressed(npz_path, **arrays)
    atomic_json_dump(provenance, out_dir / f"locked_qual_{dataset}_s42_provenance.json")
    print(f"[Package C] PASS {dataset}: saved {npz_path} ({len(arrays)} arrays, {len(provenance['verifications'])} exact CM matches)", flush=True)
    return provenance


def main() -> None:
    ap = argparse.ArgumentParser(description="Package C locked qualitative exporter with cell-by-cell CM verification.")
    ap.add_argument("--dataset", choices=["loveda", "openearthmap", "both"], default="both")
    ap.add_argument("--repo", type=Path, default=Path("/content/GeoRecViT"))
    ap.add_argument("--cache", type=Path, default=Path("/content/georecvit_cache"))
    ap.add_argument("--ckpt_root", type=Path, required=True)
    ap.add_argument("--results_dir", type=Path, default=None)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--no_refinement", action="store_true")
    a = ap.parse_args()
    res_dir = a.results_dir or (a.repo / "results" / "track_b")
    ds_list = ["loveda", "openearthmap"] if a.dataset == "both" else [a.dataset]
    for ds in ds_list:
        run_dataset(ds, a.repo, a.cache, a.ckpt_root, res_dir, a.out_dir, include_refinement=(not a.no_refinement))


if __name__ == "__main__":
    main()
