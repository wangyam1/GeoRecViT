"""Atomic per-epoch resume checkpoints, runtime norm assertions, and provenance helpers."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
from typing import Any, Dict, Optional

import numpy as np
import torch

EXPECTED_DINO_SAT_MEAN = (0.430, 0.411, 0.296)
EXPECTED_DINO_SAT_STD = (0.213, 0.156, 0.143)
EXPECTED_SAM2_MEAN = (0.485, 0.456, 0.406)
EXPECTED_SAM2_STD = (0.229, 0.224, 0.225)

REQUIRED_RESUME_KEYS = (
    "epoch",
    "opt_steps_done",
    "model_state",
    "best_state",
    "best_miou",
    "best_epoch",
    "history",
    "optimizer_state",
    "scheduler_state",
    "scaler_state",
    "rng_state",
    "split_hashes",
    "effective_train_fingerprint",
    "config",
    "source_version",
)


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json_dump(data: Any, path: str | Path, indent: Optional[int] = 2) -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dst)
    return dst


def atomic_torch_save(obj: Any, path: str | Path) -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dst)
    return dst


def capture_rng_state() -> Dict[str, Any]:
    """Capture Python, NumPy, Torch CPU, and Torch CUDA RNG states without advancing them."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": (
            [s.clone() for s in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available()
            else None
        ),
    }


def restore_rng_state(rng_state: Dict[str, Any]) -> None:
    """Restore Python, NumPy, Torch CPU, and Torch CUDA RNG states."""
    random.setstate(rng_state["python"])
    np.random.set_state(rng_state["numpy"])
    torch.set_rng_state(rng_state["torch_cpu"].to(dtype=torch.uint8, device="cpu"))
    if torch.cuda.is_available() and rng_state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(
            [s.to(dtype=torch.uint8, device="cpu") for s in rng_state["torch_cuda"]]
        )


def atomic_save_resume_checkpoint(payload: Dict[str, Any], path: str | Path) -> Path:
    """Atomically write an immutable per-epoch resume checkpoint and read it back to verify integrity."""
    missing = [k for k in REQUIRED_RESUME_KEYS if k not in payload]
    if missing:
        raise ValueError(f"Resume checkpoint payload missing required keys: {missing}")
    dst = atomic_torch_save(payload, path)

    # Read-back verification immediately after atomic rename
    reloaded = torch.load(dst, map_location="cpu", weights_only=False)
    for k in REQUIRED_RESUME_KEYS:
        if k not in reloaded:
            raise RuntimeError(f"Read-back verification failed for '{dst}': missing key '{k}'")
    if int(reloaded["epoch"]) != int(payload["epoch"]):
        raise RuntimeError(f"Read-back epoch mismatch in '{dst}': {reloaded['epoch']} != {payload['epoch']}")
    if reloaded["split_hashes"] != payload["split_hashes"]:
        raise RuntimeError(f"Read-back split_hashes mismatch in '{dst}'")
    if reloaded["effective_train_fingerprint"] != payload["effective_train_fingerprint"]:
        raise RuntimeError(f"Read-back effective_train_fingerprint mismatch in '{dst}'")
    if int(reloaded["opt_steps_done"]) != int(payload["opt_steps_done"]):
        raise RuntimeError(f"Read-back opt_steps_done mismatch in '{dst}'")
    return dst


def load_and_verify_resume_checkpoint(
    path: str | Path,
    *,
    expected_split_hashes: Dict[str, Any],
    expected_effective_fingerprint: Dict[str, Any],
    expected_source_version: Dict[str, Any],
) -> Dict[str, Any]:
    """Load a per-epoch resume checkpoint and strictly lock ALL training conditions & code version.

    Only operational path/resume args (save_dir, output_json, cache_dir, resume_ckpt,
    save_resume_ckpt, stop_after_epoch) are excluded from `effective_train_fingerprint`.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    missing = [k for k in REQUIRED_RESUME_KEYS if k not in ckpt]
    if missing:
        raise RuntimeError(f"Resume checkpoint '{path}' missing required keys: {missing}")
    if ckpt["split_hashes"] != expected_split_hashes:
        raise RuntimeError(
            f"Resume split_hashes mismatch: ckpt={ckpt['split_hashes']} vs current={expected_split_hashes}"
        )
    got_fp = ckpt["effective_train_fingerprint"]
    if got_fp != expected_effective_fingerprint:
        diffs = {
            k: {"ckpt": got_fp.get(k), "current": expected_effective_fingerprint.get(k)}
            for k in sorted(set(got_fp.keys()) | set(expected_effective_fingerprint.keys()))
            if got_fp.get(k) != expected_effective_fingerprint.get(k)
        }
        raise RuntimeError(f"Resume training condition mismatch (refusing mixed conditions): {diffs}")
    src = ckpt["source_version"]
    if src != expected_source_version:
        raise RuntimeError(
            f"Resume source_version mismatch: ckpt={src} vs current={expected_source_version}"
        )
    return ckpt


def assert_expected_norm_buffers(
    *,
    dinov3: Optional[Any] = None,
    sam2: Optional[Any] = None,
    atol: float = 1e-3,
) -> Dict[str, Optional[list[float]]]:
    """Assert exact runtime pixel_mean/pixel_std buffers to prevent silent ImageNet fallback."""
    out: Dict[str, Optional[list[float]]] = {
        "dinov3_pixel_mean": None,
        "dinov3_pixel_std": None,
        "sam2_pixel_mean": None,
        "sam2_pixel_std": None,
    }
    if dinov3 is not None:
        d_mean = dinov3.pixel_mean.detach().float().view(-1).cpu()
        d_std = dinov3.pixel_std.detach().float().view(-1).cpu()
        exp_m = torch.tensor(EXPECTED_DINO_SAT_MEAN, dtype=torch.float32)
        exp_s = torch.tensor(EXPECTED_DINO_SAT_STD, dtype=torch.float32)
        if not (torch.allclose(d_mean, exp_m, atol=atol) and torch.allclose(d_std, exp_s, atol=atol)):
            raise RuntimeError(
                f"DINOv3-SAT normalization buffer mismatch (silent processor fallback?): "
                f"got mean={d_mean.tolist()}, std={d_std.tolist()}; "
                f"expected mean={list(EXPECTED_DINO_SAT_MEAN)}, std={list(EXPECTED_DINO_SAT_STD)}"
            )
        out["dinov3_pixel_mean"] = [round(float(x), 6) for x in d_mean.tolist()]
        out["dinov3_pixel_std"] = [round(float(x), 6) for x in d_std.tolist()]
    if sam2 is not None:
        s_mean = sam2.pixel_mean.detach().float().view(-1).cpu()
        s_std = sam2.pixel_std.detach().float().view(-1).cpu()
        exp_m = torch.tensor(EXPECTED_SAM2_MEAN, dtype=torch.float32)
        exp_s = torch.tensor(EXPECTED_SAM2_STD, dtype=torch.float32)
        if not (torch.allclose(s_mean, exp_m, atol=atol) and torch.allclose(s_std, exp_s, atol=atol)):
            raise RuntimeError(
                f"SAM 2.1 normalization buffer mismatch: "
                f"got mean={s_mean.tolist()}, std={s_std.tolist()}; "
                f"expected mean={list(EXPECTED_SAM2_MEAN)}, std={list(EXPECTED_SAM2_STD)}"
            )
        out["sam2_pixel_mean"] = [round(float(x), 6) for x in s_mean.tolist()]
        out["sam2_pixel_std"] = [round(float(x), 6) for x in s_std.tolist()]
    return out


def hash_weight_dir(model_dir: str | Path) -> Dict[str, str]:
    p = Path(model_dir)
    if not p.is_dir():
        return {}
    return {
        f.name: file_sha256(f)
        for f in sorted(p.iterdir())
        if f.is_file() and f.suffix in (".safetensors", ".bin", ".json")
    }


def collect_runtime_fingerprint(
    script_path: str | Path,
    model_dirs: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Collect software, hardware, git commit, script SHA-256, and model weight SHAs."""
    sp = Path(script_path).resolve()
    repo_root = sp.parent.parent
    git_commit = "unknown"
    try:
        git_commit = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        pass

    def _pkg_ver(mod_name: str) -> str:
        try:
            m = __import__(mod_name)
            return str(getattr(m, "__version__", "unknown"))
        except Exception:
            return "unavailable"

    weight_shas: Dict[str, Dict[str, str]] = {}
    for label, mdir in (model_dirs or {}).items():
        if mdir:
            weight_shas[label] = hash_weight_dir(mdir)

    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "numpy": str(np.__version__),
        "transformers": _pkg_ver("transformers"),
        "datasets": _pkg_ver("datasets"),
        "PIL": _pkg_ver("PIL"),
        "git_commit": git_commit,
        "script_name": sp.name,
        "script_sha256": file_sha256(sp),
        "weight_shas": weight_shas,
    }
