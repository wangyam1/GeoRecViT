"""Reproducibility manifest and per-image metric helpers for GeoRecViT."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import random
import subprocess
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Subset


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


class _IndexedSubset(Subset):
    """Subset preserving `sample_ids`, `sample_indices`, and optional eval-mode `augment=False`."""

    def __init__(
        self,
        dataset: Any,
        indices: Sequence[int],
        augment_override: Optional[bool] = None,
    ) -> None:
        ds_ref = dataset
        if augment_override is not None and hasattr(dataset, "augment"):
            ds_ref = copy.copy(dataset)
            ds_ref.augment = bool(augment_override)
        super().__init__(ds_ref, [int(i) for i in indices])
        base_ids = _extract_sample_ids(dataset)
        self.sample_ids: List[str] = [base_ids[i] for i in self.indices]
        if hasattr(dataset, "sample_indices"):
            base_idx = list(dataset.sample_indices)
            self.sample_indices: List[int] = [int(base_idx[i]) for i in self.indices]
        else:
            self.sample_indices = [int(i) for i in self.indices]


def summarize_dataset(ds: Any, include_all_ids: bool = True) -> Dict[str, Any]:
    """Summarize a dataset split with count, SHA-256 hash, preview, and optional full ID list."""
    ids = _extract_sample_ids(ds)
    summary: Dict[str, Any] = {
        "num_samples": len(ids),
        "ids_sha256": _sha256_ids(ids),
        "sample_ids_preview": _preview_ids(ids, k=5),
    }
    if include_all_ids:
        summary["sample_ids"] = ids
    return summary


def split_train_dev_dataset(
    train_ds: Any,
    dev_fraction: float,
    seed: int = 42,
    disable_dev_augment: bool = True,
) -> Tuple[_IndexedSubset, _IndexedSubset]:
    """Deterministically partition `train_ds` into strictly disjoint `(train_sub, dev_sub)`.

    Preserves `.sample_ids` and `.sample_indices` on both returned `Subset` objects so
    `build_dataset_manifest` can audit full IDs and assert zero train/dev/val overlap.
    When `disable_dev_augment=True` (default), `dev_sub` evaluates without random D4
    augmentation while leaving `train_sub` augmentation untouched.
    """
    frac = float(dev_fraction)
    if not (0.0 < frac < 1.0):
        raise ValueError(f"dev_fraction must be strictly in (0, 1), got {dev_fraction}")
    n = len(train_ds)
    if n < 2:
        raise ValueError(f"Cannot split dataset with fewer than 2 samples (got n={n})")
    n_dev = max(1, min(n - 1, int(round(n * frac))))
    perm = list(range(n))
    rng = random.Random(int(seed))
    rng.shuffle(perm)
    dev_indices = sorted(perm[:n_dev])
    train_indices = sorted(perm[n_dev:])

    train_sub = _IndexedSubset(train_ds, train_indices, augment_override=None)
    dev_sub = _IndexedSubset(
        train_ds,
        dev_indices,
        augment_override=(False if disable_dev_augment else None),
    )
    if len(set(train_sub.indices) & set(dev_sub.indices)) != 0:
        raise AssertionError("Internal error: train/dev indices overlap after split")
    base_ids = _extract_sample_ids(train_ds)
    if len(set(base_ids)) == len(base_ids):
        id_overlap = set(train_sub.sample_ids) & set(dev_sub.sample_ids)
        if id_overlap:
            raise AssertionError(
                f"Internal error: train/dev sample_ids overlap ({len(id_overlap)} IDs)"
            )
    return train_sub, dev_sub


def build_dataset_manifest(
    train_ds: Any,
    val_ds: Any,
    extra: Optional[Dict[str, Any]] = None,
    assert_no_overlap: bool = False,
    dev_ds: Any = None,
    include_all_ids: bool = True,
) -> Dict[str, Any]:
    """Build deterministic split provenance manifest with exact overlap verification.

    Args:
        train_ds: Training dataset (or None for val-only evaluation).
        val_ds: Official validation dataset (or None).
        extra: Optional extra metadata fields merged into the manifest dict.
        assert_no_overlap: If True, raises AssertionError on any train/dev/val ID overlap.
        dev_ds: Optional internal development split held out from train_ds for model selection.
        include_all_ids: If True (default), stores complete `sample_ids` lists for full auditability.
    """
    train_sum = summarize_dataset(train_ds, include_all_ids=include_all_ids)
    val_sum = summarize_dataset(val_ds, include_all_ids=include_all_ids)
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
        "train_samples": train_sum["num_samples"],
        "val_samples": val_sum["num_samples"],
        "train_ids_sha256": train_sum["ids_sha256"],
        "val_ids_sha256": val_sum["ids_sha256"],
        "train_sample_ids_preview": train_sum["sample_ids_preview"],
        "val_sample_ids_preview": val_sum["sample_ids_preview"],
        "train_val_overlap_count": int(overlap_count),
        "gpu_name": _get_gpu_name(),
        "torch_version": str(torch.__version__),
        "git_commit": _get_git_commit(),
    }
    if include_all_ids:
        manifest["train_sample_ids"] = train_sum["sample_ids"]
        manifest["val_sample_ids"] = val_sum["sample_ids"]

    if dev_ds is not None:
        dev_sum = summarize_dataset(dev_ds, include_all_ids=include_all_ids)
        dev_ids = _extract_sample_ids(dev_ds)
        tr_dev_overlap = (set(train_ids) & set(dev_ids)) if (train_ids and dev_ids) else set()
        dev_val_overlap = (set(dev_ids) & set(val_ids)) if (dev_ids and val_ids) else set()
        if assert_no_overlap and tr_dev_overlap:
            raise AssertionError(
                f"Train/dev split overlap detected ({len(tr_dev_overlap)} overlapping IDs; "
                f"examples={sorted(tr_dev_overlap)[:5]}). Refusing to proceed."
            )
        if assert_no_overlap and dev_val_overlap:
            raise AssertionError(
                f"Dev/val split overlap detected ({len(dev_val_overlap)} overlapping IDs; "
                f"examples={sorted(dev_val_overlap)[:5]}). Refusing to proceed."
            )
        manifest["dev_samples"] = dev_sum["num_samples"]
        manifest["dev_ids_sha256"] = dev_sum["ids_sha256"]
        manifest["dev_sample_ids_preview"] = dev_sum["sample_ids_preview"]
        manifest["train_dev_overlap_count"] = int(len(tr_dev_overlap))
        manifest["dev_val_overlap_count"] = int(len(dev_val_overlap))
        if include_all_ids:
            manifest["dev_sample_ids"] = dev_sum["sample_ids"]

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
