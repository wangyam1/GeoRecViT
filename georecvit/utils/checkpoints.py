"""Lightweight checkpoint helpers saving ONLY trainable RecursiveLink modules (~30-60MB)."""

from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch


def save_georecvit_links(
    model: Any,
    output_dir: str | Path,
    tag: str = "best",
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state = {
        name: mod.state_dict() for name, mod in model.trainable_modules().items()
    }
    ckpt_path = out_dir / f"georecvit_links_{tag}.pt"
    tmp_pt = ckpt_path.with_suffix(".pt.tmp")
    with open(tmp_pt, "wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_pt, ckpt_path)

    meta: Dict[str, Any] = {
        "config": asdict(model.cfg),
        "param_counts": model.count_parameters(),
        "modules": sorted(state.keys()),
    }
    if extra_meta:
        meta["extra"] = extra_meta
    meta_path = out_dir / f"georecvit_links_{tag}.json"
    tmp_json = meta_path.with_suffix(".json.tmp")
    with open(tmp_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_json, meta_path)
    return ckpt_path


def load_georecvit_meta(ckpt_path: str | Path) -> Optional[Dict[str, Any]]:
    """Read sibling `georecvit_links_*.json` metadata for a checkpoint if present."""
    meta_path = Path(ckpt_path).with_suffix(".json")
    if not meta_path.is_file():
        return None
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_georecvit_links(
    model: Any,
    ckpt_path: str | Path,
    strict: bool = False,
    verify_expected_modules: bool = False,
    verify_exact_subkeys: bool = False,
) -> Dict[str, Any]:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    mods = model.trainable_modules()
    missing_modules = [name for name in mods.keys() if name not in state]
    if verify_expected_modules and missing_modules:
        raise RuntimeError(
            f"Checkpoint '{ckpt_path}' is missing active trainable module(s) required by "
            f"the constructed model: {missing_modules}. Checkpoint contains: "
            f"{sorted(state.keys())}; model expects: {sorted(mods.keys())}. "
            "Verify architecture flags (use_inner_link, bidir_sat_recursion, "
            "decoder_only_recursion, disable_cspr, late_cap_channels) to avoid silent random initialization."
        )
    loaded = {}
    subkey_errors = []
    for name, mod in mods.items():
        if name in state:
            res = mod.load_state_dict(state[name], strict=strict)
            loaded[name] = {
                "missing": list(res.missing_keys),
                "unexpected": list(res.unexpected_keys),
            }
            if verify_exact_subkeys and (res.missing_keys or res.unexpected_keys):
                subkey_errors.append(
                    f"{name}: missing={list(res.missing_keys)}, unexpected={list(res.unexpected_keys)}"
                )
    if subkey_errors:
        raise RuntimeError(
            f"Checkpoint '{ckpt_path}' failed exact subkey verification: {'; '.join(subkey_errors)}"
        )
    return loaded
