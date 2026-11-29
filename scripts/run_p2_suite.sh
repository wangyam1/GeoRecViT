#!/usr/bin/env bash
# =============================================================================
# GeoRecViT — P2 Minimal Reproducible GPU Experiment Suite (1x L4 24GB / bf16)
# =============================================================================
# Covers P2-1 through P2-7 from paper/audit/audit_report.md (Section 8) with:
#   - Full split manifest & overlap assertions (train_manifest.json / stage1_inner_manifest.json)
#   - Per-image mIoU & 4px boundary mIoU arrays for paired bootstrap / Wilcoxon inference
#   - Exact native window counts (3x3=9 SAM 3; 4x4=16 SAM 2.1) and tile-clustered Appendix F IDs
#
# Usage:
#   bash scripts/run_p2_suite.sh --stage p2_1
#   bash scripts/run_p2_suite.sh --stage p2_1,p2_2
#   bash scripts/run_p2_suite.sh --stage all
#   bash scripts/run_p2_suite.sh --stage p2_3 --dry-run
#
# Environment variable overrides:
#   SAM3_CKPT      Path to frozen SAM 3 sam3.pt checkpoint
#   SAM2_DIR       Path to frozen SAM 2.1 Hiera-Large directory
#   DINO_SAT_DIR   Path to frozen facebook/dinov3-vitl16-pretrain-sat493m directory
#   DINO_NAT_DIR   Path to frozen facebook/dinov3-vitl16-pretrain-lvd1689m directory
#   CACHE_DIR      Dataset cache root (contains loveda/{Train,Val} and HF OEM cache)
#   CKPT_ROOT      Root directory for checkpoints (read/write)
#   OUT_DIR        Output directory for P2 JSON logs (default: results/p2_runs)
#   PRECISION      Mixed precision mode: bf16 | fp16 | fp32 (default: bf16)
#   PYTHON         Python executable (default: python3)
#   OEM_FULL_CKPT  Optional existing 100%-train OEM Bidir links ckpt for P2-3 / P2-6
#   LOVEDA_SAM2_CKPT Optional existing LoveDA SAM 2.1 Bidir links ckpt for P2-3
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON="${PYTHON:-python3}"
PRECISION="${PRECISION:-bf16}"
CACHE_DIR="${CACHE_DIR:-/content/georecvit_cache/datasets}"
WEIGHTS_ROOT="${WEIGHTS_ROOT:-/content/georecvit_cache/weights}"
SAM3_CKPT="${SAM3_CKPT:-${WEIGHTS_ROOT}/sam3/sam3.pt}"
SAM2_DIR="${SAM2_DIR:-${WEIGHTS_ROOT}/sam2.1-hiera-large}"
DINO_SAT_DIR="${DINO_SAT_DIR:-${WEIGHTS_ROOT}/dinov3-vitl16-pretrain-sat493m}"
DINO_NAT_DIR="${DINO_NAT_DIR:-${WEIGHTS_ROOT}/dinov3-vitl16-pretrain-lvd1689m}"
CKPT_ROOT="${CKPT_ROOT:-/content/georecvit_cache/checkpoints/p2}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/results/p2_runs}"

# Optional pre-existing checkpoints for evaluation-only P2 stages
OEM_FULL_CKPT="${OEM_FULL_CKPT:-${CKPT_ROOT}/oem_full3000_bidir/georecvit_links_best.pt}"
LOVEDA_SAM2_CKPT="${LOVEDA_SAM2_CKPT:-${CKPT_ROOT}/loveda_sam2_bidir/georecvit_links_best.pt}"

OEM_CFG="${REPO_ROOT}/configs/openearthmap.yaml"
LOVEDA_CFG="${REPO_ROOT}/configs/loveda.yaml"

STAGES=()
DRY_RUN=0

usage() {
  cat <<EOF
Usage: bash scripts/run_p2_suite.sh [OPTIONS]

Options:
  --stage <list>   Stage(s) to run: p2_1, p2_2, p2_3, p2_4, p2_5, p2_6, p2_7, or all.
                   May be comma-separated or repeated (e.g. --stage p2_1,p2_2).
  --dry-run        Print commands without executing them.
  -h, --help       Show this help message.

Stages:
  p2_1  Recover missing OEM 100% B & B<->B raw JSON logs (val500)
  p2_2  Clean matched Stage-1 InnerLink ablation on L4 v5.1 (OEM 360/val100)
  p2_3  Full-split Appendices A-F re-eval (val500 OEM SAM 3 & val1669 LoveDA SAM 2.1)
  p2_4  Full 2,522-image LoveDA v5.1 Stage 2b verification & LR/SAD diagnostic sweep
  p2_5  Complete DINOv3-LVD-1689M replacement (Stage 2b R=3 OEM val100/val500 + LoveDA)
  p2_6  Directly measured R=1,2,3 sparse vs dense vs un-cached full re-pass latency
  p2_7  Multi-seed variance (seeds 42, 123, 2027) & matched-capacity DINOv3-SAT baseline
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage)
      [[ $# -ge 2 ]] || { echo "Error: --stage requires an argument" >&2; exit 2; }
      IFS=',' read -ra _parts <<< "$2"
      for _p in "${_parts[@]}"; do
        STAGES+=("$_p")
      done
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ${#STAGES[@]} -eq 0 ]]; then
  echo "Error: specify at least one --stage (e.g. --stage p2_1 or --stage all)." >&2
  usage >&2
  exit 2
fi

if [[ "${DRY_RUN}" -eq 0 ]]; then
  mkdir -p "${CKPT_ROOT}" "${OUT_DIR}"
fi

run_cmd() {
  echo "[p2] $*"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}" "$@"
  fi
}

# -----------------------------------------------------------------------------
# P2-1: Recover Missing OEM 100% B & B<->B Raw JSON Logs (val500)
# -----------------------------------------------------------------------------
run_p2_1() {
  echo "=== [P2-1] OEM 100% Full-Split DINOv3-SAT Alone (B) & Self-Recursion (B<->B) ==="
  local dir_b="${CKPT_ROOT}/p2_1_oem_full3000_b_only"
  local dir_b2b="${CKPT_ROOT}/p2_1_oem_full3000_b2b"

  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_dinov3_baseline.py" \
    --config "${OEM_CFG}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${dir_b}" \
    --num_rounds 1 \
    --epochs 4 \
    --eval_full_val \
    --precision "${PRECISION}" \
    --seed 42 \
    --output_json "${OUT_DIR}/oem_final_full3000_b_only_r1_val500.json"

  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_dinov3_baseline.py" \
    --config "${OEM_CFG}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${dir_b2b}" \
    --anchor_ckpt "${dir_b}/dinov3_only_best.pt" \
    --freeze_round1_anchor \
    --anchor_perturb_prob 0.50 \
    --num_rounds 3 \
    --top_m_windows 3 \
    --epochs 3 \
    --eval_full_val \
    --precision "${PRECISION}" \
    --seed 42 \
    --output_json "${OUT_DIR}/oem_final_full3000_b2b_r3m3_val500.json"
}

# -----------------------------------------------------------------------------
# P2-2: Clean Matched Stage-1 InnerLink Ablation on L4 v5.1 (OEM 360 / val100)
# -----------------------------------------------------------------------------
run_p2_2() {
  echo "=== [P2-2] Matched L4 v5.1 Stage-1 InnerLink Ablation (WITH vs WITHOUT) ==="
  local inner_dir="${CKPT_ROOT}/p2_2_oem360_inner"
  local with_2a="${CKPT_ROOT}/p2_2_oem360_with_inner_s2a"
  local with_2b="${CKPT_ROOT}/p2_2_oem360_with_inner_s2b"
  local wo_2a="${CKPT_ROOT}/p2_2_oem360_wo_inner_s2a"
  local wo_2b="${CKPT_ROOT}/p2_2_oem360_wo_inner_s2b"

  # Stage 1 restricted strictly to 360 train tiles (identical to Stage 2 split)
  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_inner.py" \
    --config "${OEM_CFG}" \
    --expert_a sam3 \
    --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${inner_dir}" \
    --max_samples 360 \
    --epochs 2 \
    --precision "${PRECISION}" \
    --seed 42

  # Arm A: WITH Stage-1 InnerLink (v5.1 ASPP, L4 bf16)
  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_outer.py" \
    --config "${OEM_CFG}" \
    --expert_a sam3 \
    --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --inner_ckpt "${inner_dir}/georecvit_links_inner_warmstart.pt" \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${with_2a}" \
    --num_rounds 1 \
    --epochs 4 \
    --max_train_samples 360 \
    --max_val_samples 100 \
    --precision "${PRECISION}" \
    --seed 42

  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_outer.py" \
    --config "${OEM_CFG}" \
    --expert_a sam3 \
    --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --anchor_ckpt "${with_2a}/georecvit_links_best.pt" \
    --freeze_round1_anchor \
    --bidir_sat_recursion \
    --anchor_perturb_prob 0.50 \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${with_2b}" \
    --num_rounds 3 \
    --top_m_windows 3 \
    --epochs 3 \
    --max_train_samples 360 \
    --max_val_samples 100 \
    --precision "${PRECISION}" \
    --seed 42

  # Arm B: WITHOUT Stage-1 InnerLink (matched v5.1 ASPP, L4 bf16)
  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_outer.py" \
    --config "${OEM_CFG}" \
    --expert_a sam3 \
    --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --no_inner_link \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${wo_2a}" \
    --num_rounds 1 \
    --epochs 4 \
    --max_train_samples 360 \
    --max_val_samples 100 \
    --precision "${PRECISION}" \
    --seed 42

  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_outer.py" \
    --config "${OEM_CFG}" \
    --expert_a sam3 \
    --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --no_inner_link \
    --anchor_ckpt "${wo_2a}/georecvit_links_best.pt" \
    --freeze_round1_anchor \
    --bidir_sat_recursion \
    --anchor_perturb_prob 0.50 \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${wo_2b}" \
    --num_rounds 3 \
    --top_m_windows 3 \
    --epochs 3 \
    --max_train_samples 360 \
    --max_val_samples 100 \
    --precision "${PRECISION}" \
    --seed 42
}

# -----------------------------------------------------------------------------
# P2-3: Full-Split Appendices A-F Re-Evaluation (val500 & val1669) + Per-Image Stats
# -----------------------------------------------------------------------------
run_p2_3() {
  echo "=== [P2-3] Full-Split Appendices A-F (val1669 LoveDA SAM 2.1 & val500 OEM SAM 3) ==="
  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/eval_appendix.py" \
    --config "${LOVEDA_CFG}" \
    --expert_a sam2 \
    --sam2_dir "${SAM2_DIR}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --links_ckpt "${LOVEDA_SAM2_CKPT}" \
    --cache_dir "${CACHE_DIR}" \
    --bidir_sat_recursion \
    --top_m_windows 5 \
    --max_val_samples -1 \
    --precision "${PRECISION}" \
    --output_dir "${OUT_DIR}/p2_3_loveda_sam2_val1669_appendix"

  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/eval_appendix.py" \
    --config "${OEM_CFG}" \
    --expert_a sam3 \
    --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --links_ckpt "${OEM_FULL_CKPT}" \
    --cache_dir "${CACHE_DIR}" \
    --bidir_sat_recursion \
    --top_m_windows 3 \
    --max_val_samples -1 \
    --precision "${PRECISION}" \
    --output_dir "${OUT_DIR}/p2_3_oem_full3000_val500_appendix"
}

# -----------------------------------------------------------------------------
# P2-4: Verify Full 2,522-Image LoveDA v5.1 Stage 2b + Diagnose Anchor-Overfitting
# -----------------------------------------------------------------------------
run_p2_4() {
  echo "=== [P2-4] Full 2,522-Image LoveDA v5.1 Stage 2a -> 2b LR/SAD Diagnostic Sweep ==="
  local inner_dir="${CKPT_ROOT}/p2_4_loveda_full2522_inner"
  local s2a_dir="${CKPT_ROOT}/p2_4_loveda_full2522_s2a"

  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_inner.py" \
    --config "${LOVEDA_CFG}" \
    --expert_a sam3 \
    --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${inner_dir}" \
    --max_samples 800 \
    --epochs 2 \
    --precision "${PRECISION}" \
    --seed 42

  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_outer.py" \
    --config "${LOVEDA_CFG}" \
    --expert_a sam3 \
    --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --inner_ckpt "${inner_dir}/georecvit_links_inner_warmstart.pt" \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${s2a_dir}" \
    --num_rounds 1 \
    --epochs 2 \
    --max_train_samples -1 \
    --max_val_samples 400 \
    --precision "${PRECISION}" \
    --seed 42

  # Sweep smaller Stage-2b LR (1e-4, 5e-5) and SAD (0.50, 0.70) on full 2,522 train tiles
  for lr in 1e-4 5e-5; do
    for sad in 0.50 0.70; do
      local tag="lr${lr}_sad${sad//./}"
      local s2b_dir="${CKPT_ROOT}/p2_4_loveda_full2522_s2b_${tag}"
      run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_outer.py" \
        --config "${LOVEDA_CFG}" \
        --expert_a sam3 \
        --sam3_ckpt "${SAM3_CKPT}" \
        --dinov3_dir "${DINO_SAT_DIR}" \
        --anchor_ckpt "${s2a_dir}/georecvit_links_best.pt" \
        --freeze_round1_anchor \
        --bidir_sat_recursion \
        --anchor_perturb_prob "${sad}" \
        --lr "${lr}" \
        --cache_dir "${CACHE_DIR}" \
        --save_dir "${s2b_dir}" \
        --num_rounds 3 \
        --top_m_windows 3 \
        --epochs 2 \
        --max_train_samples -1 \
        --max_val_samples 400 \
        --precision "${PRECISION}" \
        --seed 42

      run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/eval_georecvit.py" \
        --config "${LOVEDA_CFG}" \
        --expert_a sam3 \
        --sam3_ckpt "${SAM3_CKPT}" \
        --dinov3_dir "${DINO_SAT_DIR}" \
        --links_ckpt "${s2b_dir}/georecvit_links_best.pt" \
        --cache_dir "${CACHE_DIR}" \
        --bidir_sat_recursion \
        --rounds_list 1 2 3 \
        --windows_list 3 \
        --max_val_samples -1 \
        --precision "${PRECISION}" \
        --output_json "${OUT_DIR}/p2_4_loveda_full2522_bidir_${tag}_val1669.json"
    done
  done
}

# -----------------------------------------------------------------------------
# P2-5: Complete DINOv3-LVD-1689M Natural-Image Replacement (OEM R=3/val500 + LoveDA)
# -----------------------------------------------------------------------------
run_p2_5() {
  echo "=== [P2-5] DINOv3-LVD-1689M Replacement (OEM Stage 2a/2b val500 + LoveDA val200 + VRAM) ==="
  local oem_inner="${CKPT_ROOT}/p2_5_oem_dinonat_inner"
  local oem_2a="${CKPT_ROOT}/p2_5_oem_dinonat_s2a"
  local oem_2b="${CKPT_ROOT}/p2_5_oem_dinonat_s2b"
  local lov_inner="${CKPT_ROOT}/p2_5_loveda_dinonat_inner"
  local lov_b="${CKPT_ROOT}/p2_5_loveda_dinonat_b_only"
  local lov_2a="${CKPT_ROOT}/p2_5_loveda_dinonat_s2a"
  local lov_2b="${CKPT_ROOT}/p2_5_loveda_dinonat_s2b"

  # OEM Stage 1 -> 2a -> 2b Bidir + val500 + Appendix VRAM
  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_inner.py" \
    --config "${OEM_CFG}" --expert_a sam3 --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_NAT_DIR}" --cache_dir "${CACHE_DIR}" \
    --save_dir "${oem_inner}" --max_samples 360 --epochs 2 --precision "${PRECISION}" --seed 42

  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_outer.py" \
    --config "${OEM_CFG}" --expert_a sam3 --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_NAT_DIR}" --inner_ckpt "${oem_inner}/georecvit_links_inner_warmstart.pt" \
    --cache_dir "${CACHE_DIR}" --save_dir "${oem_2a}" --num_rounds 1 --epochs 4 \
    --max_train_samples 360 --max_val_samples 100 --precision "${PRECISION}" --seed 42

  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_outer.py" \
    --config "${OEM_CFG}" --expert_a sam3 --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_NAT_DIR}" --anchor_ckpt "${oem_2a}/georecvit_links_best.pt" \
    --freeze_round1_anchor --bidir_sat_recursion --anchor_perturb_prob 0.50 \
    --cache_dir "${CACHE_DIR}" --save_dir "${oem_2b}" --num_rounds 3 --top_m_windows 3 \
    --epochs 3 --max_train_samples 360 --max_val_samples 100 --precision "${PRECISION}" --seed 42

  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/eval_georecvit.py" \
    --config "${OEM_CFG}" --expert_a sam3 --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_NAT_DIR}" --links_ckpt "${oem_2b}/georecvit_links_best.pt" \
    --cache_dir "${CACHE_DIR}" --bidir_sat_recursion --rounds_list 1 2 3 --windows_list 3 \
    --max_val_samples -1 --precision "${PRECISION}" \
    --output_json "${OUT_DIR}/p2_5_oem_dinonat_bidir_val500.json"

  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/eval_appendix.py" \
    --config "${OEM_CFG}" --expert_a sam3 --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_NAT_DIR}" --links_ckpt "${oem_2b}/georecvit_links_best.pt" \
    --cache_dir "${CACHE_DIR}" --bidir_sat_recursion --top_m_windows 3 \
    --max_val_samples 120 --precision "${PRECISION}" \
    --output_dir "${OUT_DIR}/p2_5_oem_dinonat_appendix"

  # LoveDA B_nat alone + Stage 1 -> 2a -> 2b Bidir (320 / val200)
  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_dinov3_baseline.py" \
    --config "${LOVEDA_CFG}" --dinov3_dir "${DINO_NAT_DIR}" --cache_dir "${CACHE_DIR}" \
    --save_dir "${lov_b}" --num_rounds 1 --epochs 4 --max_train_samples 320 --max_val_samples 200 \
    --precision "${PRECISION}" --seed 42 --output_json "${OUT_DIR}/p2_5_loveda_dinonat_b_only_val200.json"

  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_inner.py" \
    --config "${LOVEDA_CFG}" --expert_a sam3 --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_NAT_DIR}" --cache_dir "${CACHE_DIR}" \
    --save_dir "${lov_inner}" --max_samples 320 --epochs 2 --precision "${PRECISION}" --seed 42

  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_outer.py" \
    --config "${LOVEDA_CFG}" --expert_a sam3 --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_NAT_DIR}" --inner_ckpt "${lov_inner}/georecvit_links_inner_warmstart.pt" \
    --cache_dir "${CACHE_DIR}" --save_dir "${lov_2a}" --num_rounds 1 --epochs 4 \
    --max_train_samples 320 --max_val_samples 200 --precision "${PRECISION}" --seed 42

  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_outer.py" \
    --config "${LOVEDA_CFG}" --expert_a sam3 --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_NAT_DIR}" --anchor_ckpt "${lov_2a}/georecvit_links_best.pt" \
    --freeze_round1_anchor --bidir_sat_recursion --anchor_perturb_prob 0.50 \
    --cache_dir "${CACHE_DIR}" --save_dir "${lov_2b}" --num_rounds 3 --top_m_windows 3 \
    --epochs 3 --max_train_samples 320 --max_val_samples 200 --precision "${PRECISION}" --seed 42
}

# -----------------------------------------------------------------------------
# P2-6: Directly Measured R=1, 2, 3 Latency & True Un-Cached Full Re-Pass Benchmark
# -----------------------------------------------------------------------------
run_p2_6() {
  echo "=== [P2-6] Directly Measured R=1,2,3 Sparse vs Dense vs Un-Cached Re-Pass Latency ==="
  # 1. Measure R=1, R=2, R=3 separately (no interpolation!) for sparse M=3/9 and dense M=9/9
  for r in 1 2 3; do
    run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/eval_georecvit.py" \
      --config "${OEM_CFG}" \
      --expert_a sam3 \
      --sam3_ckpt "${SAM3_CKPT}" \
      --dinov3_dir "${DINO_SAT_DIR}" \
      --links_ckpt "${OEM_FULL_CKPT}" \
      --cache_dir "${CACHE_DIR}" \
      --bidir_sat_recursion \
      --rounds_list "${r}" \
      --windows_list 3 9 \
      --max_val_samples 55 \
      --precision "${PRECISION}" \
      --output_json "${OUT_DIR}/p2_6_oem_sam3_latency_R${r}_m3_m9.json"
  done

  # 2. Controlled 50-tile (+5 warmup) wall-clock microbenchmark comparing cached sparse vs dense vs un-cached R-pass
  run_cmd "${PYTHON}" - "${OEM_CFG}" "${SAM3_CKPT}" "${DINO_SAT_DIR}" "${OEM_FULL_CKPT}" "${CACHE_DIR}" "${PRECISION}" "${OUT_DIR}/p2_6_microbench_50tiles.json" <<'PYEOF'
import json
import sys
import time
from pathlib import Path
import torch

from georecvit.data import build_rs_datasets, load_yaml_config
from georecvit.models import DINOv3Expert, GeoRecViT, GeoRecViTConfig, SAM3RecursiveBackbone
from georecvit.utils import build_dataset_manifest, load_georecvit_links
from sam3.model_builder import build_sam3_image_model

cfg_path, sam3_ckpt, dino_dir, links_ckpt, cache_dir, precision, out_json = sys.argv[1:8]
cfg = load_yaml_config(cfg_path)
ds_cfg, m_cfg = cfg["dataset"], cfg["model"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]
use_amp = device.type == "cuda" and precision != "fp32"

sam3_model = build_sam3_image_model(
    checkpoint_path=sam3_ckpt, load_from_HF=False, device=str(device),
    eval_mode=True, enable_segmentation=True, enable_inst_interactivity=False,
)
if use_amp:
    for mod in sam3_model.backbone.modules():
        if isinstance(mod, (torch.nn.Linear, torch.nn.Conv2d, torch.nn.ConvTranspose2d, torch.nn.Embedding)):
            mod.to(dtype=amp_dtype)
wrapper = SAM3RecursiveBackbone(
    sam3_model=sam3_model,
    split_block_idx=int(m_cfg.get("split_block_idx", 24)),
    resolution=int(ds_cfg.get("sam3_resolution", 1008)),
    use_grad_checkpoint=False,
)
dino = DINOv3Expert(
    model_path=dino_dir,
    input_size=int(ds_cfg.get("dinov3_resolution", 512)),
    target_grid_hw=wrapper.grid_hw,
    use_grad_checkpoint=False,
    dtype=amp_dtype if use_amp else torch.float32,
)
model_cfg = GeoRecViTConfig(
    num_classes=int(ds_cfg["num_classes"]),
    pe_dim=wrapper.embed_dim,
    sat_dim=dino.embed_dim,
    decoder_dim=wrapper.d_model,
    window_size=wrapper.window_size,
    num_recursive_rounds=3,
    sparse_top_windows=3,
    use_sam3_detr=True,
    detr_round1_only=True,
    use_dinov3=True,
    use_inner_link=True,
    use_feedback_loop=True,
    bidir_sat_recursion=True,
)
model = GeoRecViT(wrapper, dino, model_cfg).to(device)
load_georecvit_links(model, links_ckpt, strict=False)
model.eval()

_, val_ds = build_rs_datasets(cfg, cache_dir=cache_dir, max_train_samples=4, max_val_samples=55, allow_val_fallback=True)
prompts = ds_cfg["class_prompts"]
tiles = [val_ds[i]["image"].unsqueeze(0).to(device) for i in range(len(val_ds))]
warmup, timed = tiles[:5], tiles[5:55]

def bench(fn):
    with torch.inference_mode(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        for img in warmup:
            fn(img)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for img in timed:
            fn(img)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    return round(1000.0 * dt / max(len(timed), 1), 2)

report = {
    "manifest": build_dataset_manifest(None, val_ds, extra={"precision": precision, "warmup_tiles": len(warmup), "timed_tiles": len(timed)}),
    "cached_sparse_m3_ms": {f"R={r}": bench(lambda x, rr=r: model(x, class_prompts=prompts, num_rounds=rr, top_m_windows=3)) for r in (1, 2, 3)},
    "cached_dense_m9_ms": {f"R={r}": bench(lambda x, rr=r: model(x, class_prompts=prompts, num_rounds=rr, top_m_windows=9)) for r in (1, 2, 3)},
    "uncached_full_repass_ms": {f"R={r}": bench(lambda x, rr=r: [model(x, class_prompts=prompts, num_rounds=1, top_m_windows=9) for _ in range(rr)]) for r in (1, 2, 3)},
}
Path(out_json).parent.mkdir(parents=True, exist_ok=True)
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
print(json.dumps(report, indent=2), flush=True)
PYEOF
}

# -----------------------------------------------------------------------------
# P2-7: Multi-Seed Variance (42, 123, 2027) + Matched-Capacity DINOv3-SAT Baseline
# -----------------------------------------------------------------------------
run_p2_7() {
  echo "=== [P2-7] Multi-Seed Variance (42, 123, 2027) & Matched-Capacity DINOv3 Baseline ==="
  for seed in 42 123 2027; do
    # OEM controlled 12% (360 train -> eval val500)
    local oem_2a="${CKPT_ROOT}/p2_7_oem_s${seed}_s2a"
    local oem_2b="${CKPT_ROOT}/p2_7_oem_s${seed}_s2b"
    run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_outer.py" \
      --config "${OEM_CFG}" --expert_a sam3 --sam3_ckpt "${SAM3_CKPT}" \
      --dinov3_dir "${DINO_SAT_DIR}" --cache_dir "${CACHE_DIR}" \
      --save_dir "${oem_2a}" --num_rounds 1 --epochs 4 \
      --max_train_samples 360 --max_val_samples 100 --precision "${PRECISION}" --seed "${seed}"

    run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_outer.py" \
      --config "${OEM_CFG}" --expert_a sam3 --sam3_ckpt "${SAM3_CKPT}" \
      --dinov3_dir "${DINO_SAT_DIR}" --anchor_ckpt "${oem_2a}/georecvit_links_best.pt" \
      --freeze_round1_anchor --bidir_sat_recursion --anchor_perturb_prob 0.50 \
      --cache_dir "${CACHE_DIR}" --save_dir "${oem_2b}" --num_rounds 3 --top_m_windows 3 \
      --epochs 3 --max_train_samples 360 --max_val_samples 100 --precision "${PRECISION}" --seed "${seed}"

    run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/eval_georecvit.py" \
      --config "${OEM_CFG}" --expert_a sam3 --sam3_ckpt "${SAM3_CKPT}" \
      --dinov3_dir "${DINO_SAT_DIR}" --links_ckpt "${oem_2b}/georecvit_links_best.pt" \
      --cache_dir "${CACHE_DIR}" --bidir_sat_recursion --rounds_list 1 2 3 --windows_list 3 \
      --max_val_samples -1 --precision "${PRECISION}" \
      --output_json "${OUT_DIR}/p2_7_oem_bidir_seed${seed}_val500.json"

    # LoveDA controlled 12.7% (320 train / val200, SAM 2.1)
    local lov_2a="${CKPT_ROOT}/p2_7_loveda_sam2_s${seed}_s2a"
    local lov_2b="${CKPT_ROOT}/p2_7_loveda_sam2_s${seed}_s2b"
    run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_outer.py" \
      --config "${LOVEDA_CFG}" --expert_a sam2 --sam2_dir "${SAM2_DIR}" \
      --dinov3_dir "${DINO_SAT_DIR}" --cache_dir "${CACHE_DIR}" \
      --save_dir "${lov_2a}" --num_rounds 1 --epochs 4 \
      --max_train_samples 320 --max_val_samples 200 --precision "${PRECISION}" --seed "${seed}"

    run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_outer.py" \
      --config "${LOVEDA_CFG}" --expert_a sam2 --sam2_dir "${SAM2_DIR}" \
      --dinov3_dir "${DINO_SAT_DIR}" --anchor_ckpt "${lov_2a}/georecvit_links_best.pt" \
      --freeze_round1_anchor --bidir_sat_recursion --anchor_perturb_prob 0.50 \
      --cache_dir "${CACHE_DIR}" --save_dir "${lov_2b}" --num_rounds 3 --top_m_windows 5 \
      --epochs 4 --max_train_samples 320 --max_val_samples 200 --precision "${PRECISION}" --seed "${seed}"
  done

  # Matched-capacity (~20M trainable) single-backbone DINOv3-SAT decoder baseline (hidden_dim=640)
  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_dinov3_baseline.py" \
    --config "${OEM_CFG}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${CKPT_ROOT}/p2_7_oem_dinov3_matched_cap" \
    --num_rounds 1 \
    --hidden_dim 640 \
    --epochs 4 \
    --max_train_samples 360 \
    --max_val_samples 100 \
    --eval_full_val \
    --precision "${PRECISION}" \
    --seed 42 \
    --output_json "${OUT_DIR}/p2_7_oem_dinov3_matched_cap_val500.json"

  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_dinov3_baseline.py" \
    --config "${LOVEDA_CFG}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${CKPT_ROOT}/p2_7_loveda_dinov3_matched_cap" \
    --num_rounds 1 \
    --hidden_dim 640 \
    --epochs 4 \
    --max_train_samples 320 \
    --max_val_samples 200 \
    --precision "${PRECISION}" \
    --seed 42 \
    --output_json "${OUT_DIR}/p2_7_loveda_dinov3_matched_cap_val200.json"
}

for st in "${STAGES[@]}"; do
  case "${st}" in
    all)
      run_p2_1
      run_p2_2
      run_p2_3
      run_p2_4
      run_p2_5
      run_p2_6
      run_p2_7
      ;;
    p2_1) run_p2_1 ;;
    p2_2) run_p2_2 ;;
    p2_3) run_p2_3 ;;
    p2_4) run_p2_4 ;;
    p2_5) run_p2_5 ;;
    p2_6) run_p2_6 ;;
    p2_7) run_p2_7 ;;
    *)
      echo "Unknown stage '${st}'. Expected one of: p2_1..p2_7, all." >&2
      exit 2
      ;;
  esac
done

echo "[p2] Requested P2 stage(s) completed."
