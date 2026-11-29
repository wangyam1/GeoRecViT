"""Reproducibility manifest and per-image metric helpers for GeoRecViT."""

from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Optional, Sequence

import torch


def _extract_sample_ids(ds: Any) -> List[str]:
    """Extract deterministic string sample IDs from a dataset instance."""
    if ds is None:
        return []
    if hasattr(ds, "sample_ids"):
        return [str(x) for x in ds.sample_ids]
    if hasattr(ds, "pairs"):
        return [Path(p[0]).as_posix() for p in ds.pairs]
    if hasattr(ds, "sample_indices"):
        return [str(i) for i in ds.sample_indices]
    return [str(i) for i in range(len(ds))]


def _sha256_ids(sample_ids: Sequence[str]) -> Optional[str]:
    if not sample_ids:
        return None
    payload = "\n".join(sample_ids).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _preview_ids(sample_ids: Sequence[str], k: int = 5) -> Dict[str, List[str]]:
    ids = list(sample_ids)
    return {
        "first_5": ids[:k],
        "last_5": ids[-k:] if ids else [],
    }


def _get_git_commit() -> str:
    repo_root = Path(__file__).resolve().parents[2]
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def _get_gpu_name() -> str:
    if torch.cuda.is_available():
        try:
            return str(torch.cuda.get_device_name(0))
        except Exception:
            return "cuda:unknown"
    return "cpu"


def _to_json_safe(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    return obj


def build_dataset_manifest(
    train_ds: Any,
    val_ds: Any,
    extra: Optional[Dict[str, Any]] = None,
    assert_no_overlap: bool = False,
) -> Dict[str, Any]:
    """Build deterministic split provenance manifest with exact overlap verification.

    Args:
        train_ds: Training dataset (or None for val-only evaluation).
        val_ds: Validation dataset (or None).
        extra: Optional extra metadata fields merged into the manifest dict.
        assert_no_overlap: If True, raises AssertionError when train and val sample IDs overlap.
    """
    train_ids = _extract_sample_ids(train_ds)
    val_ids = _extract_sample_ids(val_ds)
    overlap_set = (set(train_ids) & set(val_ids)) if (train_ids and val_ids) else set()
    overlap_count = len(overlap_set)

    if assert_no_overlap and overlap_count > 0:
        examples = sorted(overlap_set)[:5]
        raise AssertionError(
            f"Train/val split overlap detected ({overlap_count} overlapping IDs; "
            f"examples={examples}). Refusing to proceed with training."
        )

    manifest: Dict[str, Any] = {
        "train_samples": len(train_ids),
        "val_samples": len(val_ids),
        "train_ids_sha256": _sha256_ids(train_ids),
        "val_ids_sha256": _sha256_ids(val_ids),
        "train_sample_ids_preview": _preview_ids(train_ids, k=5),
        "val_sample_ids_preview": _preview_ids(val_ids, k=5),
        "train_val_overlap_count": int(overlap_count),
        "gpu_name": _get_gpu_name(),
        "torch_version": str(torch.__version__),
        "git_commit": _get_git_commit(),
    }
    if extra:
        safe_extra = _to_json_safe(extra)
        for k, v in safe_extra.items():
            if k not in manifest:
                manifest[k] = v
    return manifest


@torch.no_grad()
def compute_per_image_miou(
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    ignore_index: int = 255,
) -> float:
    """Compute per-tile macro mIoU (%) over classes present in target or pred union."""
    p = pred.detach().reshape(-1).to(dtype=torch.int64, device="cpu")
    t = target.detach().reshape(-1).to(dtype=torch.int64, device="cpu")
    valid = (t != ignore_index) & (t >= 0) & (t < num_classes)
    if not valid.any():
        return 0.0
    p_v = p[valid].clamp(0, num_classes - 1)
    t_v = t[valid]
    idx = t_v * num_classes + p_v
    cm = (
        torch.bincount(idx, minlength=num_classes * num_classes)
        .view(num_classes, num_classes)
        .double()
    )
    tp = torch.diag(cm)
    fp = cm.sum(dim=0) - tp
    fn = cm.sum(dim=1) - tp
    union = tp + fp + fn
    valid_cls = union > 0
    if not valid_cls.any():
        return 0.0
    iou = tp[valid_cls] / union[valid_cls]
    return round(float(iou.mean().item() * 100.0), 4)
