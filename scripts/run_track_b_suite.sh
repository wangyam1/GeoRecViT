#!/usr/bin/env bash
# =============================================================================
# GeoRecViT — Track B Minimal P0-Resolving GPU Experiment Suite (1x L4/A100 bf16)
# =============================================================================
# Executes the controlled Track B ablation suite (B1-B5) cleanly and reproducibly:
#   - Full sample ID manifests & zero-overlap assertions across train / dev / official val
#   - Internal train/dev split selection (`DEV_FRAC`, default 0.10) + single official val eval
#   - Per-tile integer [C, C] confusion matrices (full + 4px GT boundary band) for cluster bootstrap
#   - Matched sparse vs dense latency sweeps & automatic checkpoint architecture verification
#
# Usage:
#   bash scripts/run_track_b_suite.sh --stage b2_oem
#   bash scripts/run_track_b_suite.sh --stage b2_oem,b3_loveda320,b4_oem360_inner --dry-run
#   DEV_FRAC=0.10 bash scripts/run_track_b_suite.sh --stage b3_loveda_full
#   bash scripts/run_track_b_suite.sh --stage all
#
# Environment variable overrides:
#   SAM3_CKPT           Path to frozen SAM 3 sam3.pt checkpoint
#   SAM2_DIR            Path to frozen SAM 2.1 Hiera-Large directory
#   DINO_SAT_DIR        Path to frozen facebook/dinov3-vitl16-pretrain-sat493m directory
#   CACHE_DIR           Dataset cache root (contains loveda/{Train,Val} and HF OEM cache)
#   CKPT_ROOT           Root directory for Track B checkpoints
#   OUT_DIR             Output directory for Track B JSON logs (default: results/track_b)
#   DEV_FRAC            Internal dev validation fraction held out from train (default: 0.10)
#   DEV_SPLIT_SEED      Fixed seed for train/dev partition (default: 42)
#   CAP_HIDDEN_DIM      Hidden dim for B2 capacity-matched DINOv3 baseline (default: 384)
#   SEEDS               Space-separated seeds for B5 multi-seed runs (default: "42 123 2027")
#   PRECISION           Mixed precision mode: bf16 | fp16 | fp32 (default: bf16)
#   PYTHON              Python executable (default: python3)
#   OEM_FULL_CKPT       Existing SAM 3 full-train OEM Bidir ckpt for B1 re-eval
#   LOVEDA_FULL_CKPT    Existing SAM 3 full-train LoveDA Bidir ckpt for B1 re-eval
#   LOVEDA_SAM2_CKPT    Existing SAM 2.1 LoveDA Bidir ckpt for B1 re-eval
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
CKPT_ROOT="${CKPT_ROOT:-/content/georecvit_cache/checkpoints/track_b}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/results/track_b}"

DEV_FRAC="${DEV_FRAC:-0.10}"
DEV_SPLIT_SEED="${DEV_SPLIT_SEED:-42}"
CAP_HIDDEN_DIM="${CAP_HIDDEN_DIM:-384}"
SEEDS="${SEEDS:-42 123 2027}"
LOVEDA_FULL_ANCHOR_EPOCHS="${LOVEDA_FULL_ANCHOR_EPOCHS:-2}"
LOVEDA_FULL_S2B_EPOCHS="${LOVEDA_FULL_S2B_EPOCHS:-2}"
LOVEDA_FULL_INNER_EPOCHS="${LOVEDA_FULL_INNER_EPOCHS:-2}"

# Optional pre-existing checkpoints for B1 evaluation-only re-eval
OEM_FULL_CKPT="${OEM_FULL_CKPT:-${CKPT_ROOT}/existing/oem_full3000_bidir/georecvit_links_best.pt}"
LOVEDA_FULL_CKPT="${LOVEDA_FULL_CKPT:-${CKPT_ROOT}/existing/loveda_full2522_bidir/georecvit_links_best.pt}"
LOVEDA_SAM2_CKPT="${LOVEDA_SAM2_CKPT:-${CKPT_ROOT}/existing/loveda_sam2_bidir/georecvit_links_best.pt}"

OEM_CFG="${REPO_ROOT}/configs/openearthmap.yaml"
LOVEDA_CFG="${REPO_ROOT}/configs/loveda.yaml"

STAGES=()
DRY_RUN=0

usage() {
  cat <<EOF
Usage: bash scripts/run_track_b_suite.sh [OPTIONS]

Options:
  --stage <list>      Stage(s) to run (comma-separated or repeated):
                        b1_reeval, b2_oem, b2_loveda_cap, b3_loveda320,
                        b3_loveda_full, b4_oem360_inner, b5_sam2_loveda_full, or all.
  --dev-frac <float>  Override DEV_FRAC internal dev split fraction (default: ${DEV_FRAC}).
  --dry-run           Print commands without executing them.
  -h, --help          Show this help message.

Stages:
  b1_reeval            B1: Re-eval existing SAM 3 OEM/LoveDA & SAM 2.1 LoveDA ckpts (no TTA, per-tile CMs, sparse vs dense timing)
  b2_oem               B2: Full-split OEM (3000 train / val500) DINOv3-SAT R=1 (4 ep) + self-loop R=3 (3 ep)
  b2_loveda_cap        B2: Capacity-matched single-expert DINOv3-SAT on LoveDA (hidden_dim=${CAP_HIDDEN_DIM})
  b3_loveda320         B3: Controlled LoveDA 320-train 3-arm comparison on the EXACT SAME frozen v5.1 anchor (val200 + M=3 vs M=9)
  b3_loveda_full       B3: Full 2,522-train LoveDA v5.1 anchor + 3-arm confirmation (val1669 + M=3 vs M=9)
  b4_oem360_inner      B4: True 3-arm Stage-1 InnerLink ablation on OEM 360-train L4 v5.1 + CSPR-off & SAD-off ablations
  b5_sam2_loveda_full  B5: Full-split LoveDA SAM 2.1 (val1669) multi-seed (${SEEDS}) with internal dev selection & per-tile CMs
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
    --dev-frac)
      [[ $# -ge 2 ]] || { echo "Error: --dev-frac requires an argument" >&2; exit 2; }
      DEV_FRAC="$2"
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
  echo "Error: specify at least one --stage (e.g. --stage b2_oem or --stage all)." >&2
  usage >&2
  exit 2
fi

if [[ "${DRY_RUN}" -eq 0 ]]; then
  mkdir -p "${CKPT_ROOT}" "${OUT_DIR}"
fi

run_cmd() {
  echo "[track_b] $*"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}" "$@"
  fi
}

# -----------------------------------------------------------------------------
# B1: Re-evaluate existing checkpoints (no TTA, per-tile CMs, sparse vs dense)
# -----------------------------------------------------------------------------
run_b1_reeval() {
  echo "=== [B1] Re-evaluate Existing Checkpoints (No TTA, Per-Tile CMs, Sparse vs Dense Timing) ==="

  # OEM SAM 3 full-train (val500): R=1..3 at M=3/9 and dense M=9/9 + isolated R=1 timing
  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/eval_georecvit.py" \
    --config "${OEM_CFG}" \
    --expert_a sam3 \
    --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --links_ckpt "${OEM_FULL_CKPT}" \
    --cache_dir "${CACHE_DIR}" \
    --rounds_list 1 2 3 \
    --windows_list 3 9 \
    --max_val_samples -1 \
    --save_per_tile_cm \
    --precision "${PRECISION}" \
    --output_json "${OUT_DIR}/b1_oem_full_sam3_val500_r123_m3_m9.json"

  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/eval_georecvit.py" \
    --config "${OEM_CFG}" \
    --expert_a sam3 \
    --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --links_ckpt "${OEM_FULL_CKPT}" \
    --cache_dir "${CACHE_DIR}" \
    --rounds_list 1 \
    --windows_list 3 \
    --max_val_samples 100 \
    --no_save_per_tile_cm \
    --precision "${PRECISION}" \
    --output_json "${OUT_DIR}/b1_oem_full_sam3_timing_r1.json"

  # LoveDA SAM 3 full-train (val1669): R=1..3 at M=3/9 and dense M=9/9 + isolated R=1 timing
  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/eval_georecvit.py" \
    --config "${LOVEDA_CFG}" \
    --expert_a sam3 \
    --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --links_ckpt "${LOVEDA_FULL_CKPT}" \
    --cache_dir "${CACHE_DIR}" \
    --rounds_list 1 2 3 \
    --windows_list 3 9 \
    --max_val_samples -1 \
    --save_per_tile_cm \
    --precision "${PRECISION}" \
    --output_json "${OUT_DIR}/b1_loveda_full_sam3_val1669_r123_m3_m9.json"

  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/eval_georecvit.py" \
    --config "${LOVEDA_CFG}" \
    --expert_a sam3 \
    --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --links_ckpt "${LOVEDA_FULL_CKPT}" \
    --cache_dir "${CACHE_DIR}" \
    --rounds_list 1 \
    --windows_list 3 \
    --max_val_samples 100 \
    --no_save_per_tile_cm \
    --precision "${PRECISION}" \
    --output_json "${OUT_DIR}/b1_loveda_full_sam3_timing_r1.json"

  # LoveDA SAM 2.1 (val1669): R=1..3 at M=5/16 and dense M=16/16 + isolated R=1 timing
  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/eval_georecvit.py" \
    --config "${LOVEDA_CFG}" \
    --expert_a sam2 \
    --sam2_dir "${SAM2_DIR}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --links_ckpt "${LOVEDA_SAM2_CKPT}" \
    --cache_dir "${CACHE_DIR}" \
    --rounds_list 1 2 3 \
    --windows_list 5 16 \
    --max_val_samples -1 \
    --save_per_tile_cm \
    --precision "${PRECISION}" \
    --output_json "${OUT_DIR}/b1_loveda_sam2_val1669_r123_m5_m16.json"

  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/eval_georecvit.py" \
    --config "${LOVEDA_CFG}" \
    --expert_a sam2 \
    --sam2_dir "${SAM2_DIR}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --links_ckpt "${LOVEDA_SAM2_CKPT}" \
    --cache_dir "${CACHE_DIR}" \
    --rounds_list 1 \
    --windows_list 5 \
    --max_val_samples 100 \
    --no_save_per_tile_cm \
    --precision "${PRECISION}" \
    --output_json "${OUT_DIR}/b1_loveda_sam2_timing_r1.json"
}

# -----------------------------------------------------------------------------
# B2-OEM: Full-split OEM (3000 train / val500) DINOv3-SAT R=1 (4 ep) + B<->B R=3 (3 ep)
# -----------------------------------------------------------------------------
run_b2_oem() {
  echo "=== [B2-OEM] Full-Split OEM (3000 train / val500) DINOv3-SAT R=1 + Self-Loop R=3 (DEV_FRAC=${DEV_FRAC}) ==="
  local dir_r1="${CKPT_ROOT}/b2_oem_full3000_dinov3_r1"
  local dir_b2b="${CKPT_ROOT}/b2_oem_full3000_dinov3_b2b"

  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_dinov3_baseline.py" \
    --config "${OEM_CFG}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${dir_r1}" \
    --num_rounds 1 \
    --hidden_dim 256 \
    --epochs 4 \
    --batch_size 1 \
    --grad_accum 4 \
    --max_train_samples -1 \
    --max_val_samples -1 \
    --dev_val_fraction "${DEV_FRAC}" \
    --dev_split_seed "${DEV_SPLIT_SEED}" \
    --precision "${PRECISION}" \
    --seed 42 \
    --output_json "${OUT_DIR}/b2_oem_full3000_dinov3_r1_val500.json"

  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_dinov3_baseline.py" \
    --config "${OEM_CFG}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${dir_b2b}" \
    --anchor_ckpt "${dir_r1}/dinov3_only_best.pt" \
    --freeze_round1_anchor \
    --anchor_perturb_prob 0.50 \
    --num_rounds 3 \
    --top_m_windows 3 \
    --hidden_dim 256 \
    --epochs 3 \
    --batch_size 1 \
    --grad_accum 4 \
    --max_train_samples -1 \
    --max_val_samples -1 \
    --dev_val_fraction "${DEV_FRAC}" \
    --dev_split_seed "${DEV_SPLIT_SEED}" \
    --precision "${PRECISION}" \
    --seed 42 \
    --output_json "${OUT_DIR}/b2_oem_full3000_dinov3_b2b_r3m3_val500.json"
}

# -----------------------------------------------------------------------------
# B2-LoveDA-Cap: Capacity-matched single-expert DINOv3-SAT on LoveDA
#   Matches GeoRecViT R1 anchor capacity (~7.4-8.2M params at hidden_dim=384),
#   data, internal dev selection, grad_accum=8, and update steps!
# -----------------------------------------------------------------------------
run_b2_loveda_cap() {
  echo "=== [B2-LoveDA-Cap] Capacity-Matched DINOv3-SAT on LoveDA (hidden_dim=${CAP_HIDDEN_DIM}, DEV_FRAC=${DEV_FRAC}) ==="
  local dir_320="${CKPT_ROOT}/b2_loveda320_dinov3_cap_h${CAP_HIDDEN_DIM}"
  local dir_full="${CKPT_ROOT}/b2_loveda_full2522_dinov3_cap_h${CAP_HIDDEN_DIM}"

  # Matched to B3 320-train anchor protocol (4 ep, batch_size=1, grad_accum=8, val200)
  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_dinov3_baseline.py" \
    --config "${LOVEDA_CFG}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${dir_320}" \
    --num_rounds 1 \
    --hidden_dim "${CAP_HIDDEN_DIM}" \
    --epochs 4 \
    --batch_size 1 \
    --grad_accum 8 \
    --lr 3e-4 \
    --max_train_samples 320 \
    --max_val_samples 200 \
    --dev_val_fraction "${DEV_FRAC}" \
    --dev_split_seed "${DEV_SPLIT_SEED}" \
    --precision "${PRECISION}" \
    --seed 42 \
    --output_json "${OUT_DIR}/b2_loveda320_dinov3_cap_h${CAP_HIDDEN_DIM}_val200.json"

  # Matched to B3 full 2,522-train anchor protocol (LOVEDA_FULL_ANCHOR_EPOCHS ep, grad_accum=8, val1669)
  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_dinov3_baseline.py" \
    --config "${LOVEDA_CFG}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${dir_full}" \
    --num_rounds 1 \
    --hidden_dim "${CAP_HIDDEN_DIM}" \
    --epochs "${LOVEDA_FULL_ANCHOR_EPOCHS}" \
    --batch_size 1 \
    --grad_accum 8 \
    --lr 3e-4 \
    --max_train_samples -1 \
    --max_val_samples -1 \
    --dev_val_fraction "${DEV_FRAC}" \
    --dev_split_seed "${DEV_SPLIT_SEED}" \
    --precision "${PRECISION}" \
    --seed 42 \
    --output_json "${OUT_DIR}/b2_loveda_full2522_dinov3_cap_h${CAP_HIDDEN_DIM}_val1669.json"
}

# -----------------------------------------------------------------------------
# B3-LoveDA-320: Controlled 3-Arm Comparison on the EXACT SAME Frozen v5.1 Anchor
#   Arm 1: --decoder_only_recursion
#   Arm 2: SAM-only late re-entry (unidirectional, no --bidir_sat_recursion)
#   Arm 3: Full bidirectional (--bidir_sat_recursion)
# -----------------------------------------------------------------------------
run_b3_loveda320() {
  echo "=== [B3-LoveDA-320] Controlled 3-Arm Comparison on Shared Frozen v5.1 Anchor (DEV_FRAC=${DEV_FRAC}) ==="
  local inner_dir="${CKPT_ROOT}/b3_loveda320_inner"
  local s2a_dir="${CKPT_ROOT}/b3_loveda320_shared_anchor_s2a"
  local arm1_dir="${CKPT_ROOT}/b3_loveda320_arm1_decoder_only"
  local arm2_dir="${CKPT_ROOT}/b3_loveda320_arm2_sam_unidir"
  local arm3_dir="${CKPT_ROOT}/b3_loveda320_arm3_bidir"

  # Stage 1: InnerLink warm-start strictly on train_sub (excludes internal dev split!)
  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_inner.py" \
    --config "${LOVEDA_CFG}" \
    --expert_a sam3 \
    --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${inner_dir}" \
    --max_samples 320 \
    --dev_val_fraction "${DEV_FRAC}" \
    --dev_split_seed "${DEV_SPLIT_SEED}" \
    --epochs 2 \
    --precision "${PRECISION}" \
    --seed 42 \
    --output_json "${OUT_DIR}/b3_loveda320_stage1_inner_manifest.json"

  # Shared Stage 2a Frozen Anchor (R=1, selected on internal dev, evaluated ONCE on val200)
  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_outer.py" \
    --config "${LOVEDA_CFG}" \
    --expert_a sam3 \
    --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --inner_ckpt "${inner_dir}/georecvit_links_inner_warmstart.pt" \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${s2a_dir}" \
    --num_rounds 1 \
    --epochs 4 \
    --max_train_samples 320 \
    --max_val_samples 200 \
    --dev_val_fraction "${DEV_FRAC}" \
    --dev_split_seed "${DEV_SPLIT_SEED}" \
    --precision "${PRECISION}" \
    --seed 42 \
    --output_json "${OUT_DIR}/b3_loveda320_shared_anchor_r1_val200.json"

  # Arm 1: Decoder-only recursion (same router + refiner + CSPR + SAD + losses; zero late-ViT re-entry)
  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_outer.py" \
    --config "${LOVEDA_CFG}" \
    --expert_a sam3 \
    --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --anchor_ckpt "${s2a_dir}/georecvit_links_best.pt" \
    --freeze_round1_anchor \
    --decoder_only_recursion \
    --anchor_perturb_prob 0.50 \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${arm1_dir}" \
    --num_rounds 3 \
    --top_m_windows 3 \
    --epochs 3 \
    --max_train_samples 320 \
    --max_val_samples 200 \
    --dev_val_fraction "${DEV_FRAC}" \
    --dev_split_seed "${DEV_SPLIT_SEED}" \
    --precision "${PRECISION}" \
    --seed 42 \
    --output_json "${OUT_DIR}/b3_loveda320_arm1_decoder_only_val200.json"

  # Arm 2: SAM-only late re-entry (unidirectional, no --bidir_sat_recursion)
  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_outer.py" \
    --config "${LOVEDA_CFG}" \
    --expert_a sam3 \
    --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --anchor_ckpt "${s2a_dir}/georecvit_links_best.pt" \
    --freeze_round1_anchor \
    --anchor_perturb_prob 0.50 \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${arm2_dir}" \
    --num_rounds 3 \
    --top_m_windows 3 \
    --epochs 3 \
    --max_train_samples 320 \
    --max_val_samples 200 \
    --dev_val_fraction "${DEV_FRAC}" \
    --dev_split_seed "${DEV_SPLIT_SEED}" \
    --precision "${PRECISION}" \
    --seed 42 \
    --output_json "${OUT_DIR}/b3_loveda320_arm2_sam_unidir_val200.json"

  # Arm 3: Full bidirectional late re-entry (--bidir_sat_recursion)
  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_outer.py" \
    --config "${LOVEDA_CFG}" \
    --expert_a sam3 \
    --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --anchor_ckpt "${s2a_dir}/georecvit_links_best.pt" \
    --freeze_round1_anchor \
    --bidir_sat_recursion \
    --anchor_perturb_prob 0.50 \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${arm3_dir}" \
    --num_rounds 3 \
    --top_m_windows 3 \
    --epochs 3 \
    --max_train_samples 320 \
    --max_val_samples 200 \
    --dev_val_fraction "${DEV_FRAC}" \
    --dev_split_seed "${DEV_SPLIT_SEED}" \
    --precision "${PRECISION}" \
    --seed 42 \
    --output_json "${OUT_DIR}/b3_loveda320_arm3_bidir_val200.json"

  # Matched sparse M=3/9 vs dense M=9/9 latency & per-tile CM eval across all 3 arms
  for arm in arm1_decoder_only arm2_sam_unidir arm3_bidir; do
    run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/eval_georecvit.py" \
      --config "${LOVEDA_CFG}" \
      --expert_a sam3 \
      --sam3_ckpt "${SAM3_CKPT}" \
      --dinov3_dir "${DINO_SAT_DIR}" \
      --links_ckpt "${CKPT_ROOT}/b3_loveda320_${arm}/georecvit_links_best.pt" \
      --cache_dir "${CACHE_DIR}" \
      --rounds_list 1 2 3 \
      --windows_list 3 9 \
      --max_val_samples 200 \
      --save_per_tile_cm \
      --strict_ckpt_modules \
      --precision "${PRECISION}" \
      --output_json "${OUT_DIR}/b3_loveda320_${arm}_eval_m3_m9_val200.json"
  done
}

# -----------------------------------------------------------------------------
# B3-LoveDA-Full: Full 2,522-Train LoveDA v5.1 Anchor + 3-Arm Confirmation (val1669)
# -----------------------------------------------------------------------------
run_b3_loveda_full() {
  echo "=== [B3-LoveDA-Full] Full 2,522-Train LoveDA v5.1 Anchor + 3-Arm Confirmation (DEV_FRAC=${DEV_FRAC}) ==="
  local inner_dir="${CKPT_ROOT}/b3_loveda_full_inner"
  local s2a_dir="${CKPT_ROOT}/b3_loveda_full_shared_anchor_s2a"
  local arm1_dir="${CKPT_ROOT}/b3_loveda_full_arm1_decoder_only"
  local arm2_dir="${CKPT_ROOT}/b3_loveda_full_arm2_sam_unidir"
  local arm3_dir="${CKPT_ROOT}/b3_loveda_full_arm3_bidir"

  # Stage 1 strictly excludes the exact same internal dev split as Stage 2a/2b
  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_inner.py" \
    --config "${LOVEDA_CFG}" \
    --expert_a sam3 \
    --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${inner_dir}" \
    --max_samples -1 \
    --dev_val_fraction "${DEV_FRAC}" \
    --dev_split_seed "${DEV_SPLIT_SEED}" \
    --epochs "${LOVEDA_FULL_INNER_EPOCHS}" \
    --precision "${PRECISION}" \
    --seed 42 \
    --output_json "${OUT_DIR}/b3_loveda_full_stage1_inner_manifest.json"

  # Shared Stage 2a Anchor (R=1, selected on internal dev, evaluated ONCE on val1669)
  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_outer.py" \
    --config "${LOVEDA_CFG}" \
    --expert_a sam3 \
    --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --inner_ckpt "${inner_dir}/georecvit_links_inner_warmstart.pt" \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${s2a_dir}" \
    --num_rounds 1 \
    --epochs "${LOVEDA_FULL_ANCHOR_EPOCHS}" \
    --max_train_samples -1 \
    --max_val_samples -1 \
    --dev_val_fraction "${DEV_FRAC}" \
    --dev_split_seed "${DEV_SPLIT_SEED}" \
    --precision "${PRECISION}" \
    --seed 42 \
    --output_json "${OUT_DIR}/b3_loveda_full_shared_anchor_r1_val1669.json"

  # Arm 1: Decoder-only recursion
  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_outer.py" \
    --config "${LOVEDA_CFG}" \
    --expert_a sam3 \
    --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --anchor_ckpt "${s2a_dir}/georecvit_links_best.pt" \
    --freeze_round1_anchor \
    --decoder_only_recursion \
    --anchor_perturb_prob 0.50 \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${arm1_dir}" \
    --num_rounds 3 \
    --top_m_windows 3 \
    --epochs "${LOVEDA_FULL_S2B_EPOCHS}" \
    --max_train_samples -1 \
    --max_val_samples -1 \
    --dev_val_fraction "${DEV_FRAC}" \
    --dev_split_seed "${DEV_SPLIT_SEED}" \
    --precision "${PRECISION}" \
    --seed 42 \
    --output_json "${OUT_DIR}/b3_loveda_full_arm1_decoder_only_val1669.json"

  # Arm 2: SAM-only late re-entry (unidirectional)
  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_outer.py" \
    --config "${LOVEDA_CFG}" \
    --expert_a sam3 \
    --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --anchor_ckpt "${s2a_dir}/georecvit_links_best.pt" \
    --freeze_round1_anchor \
    --anchor_perturb_prob 0.50 \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${arm2_dir}" \
    --num_rounds 3 \
    --top_m_windows 3 \
    --epochs "${LOVEDA_FULL_S2B_EPOCHS}" \
    --max_train_samples -1 \
    --max_val_samples -1 \
    --dev_val_fraction "${DEV_FRAC}" \
    --dev_split_seed "${DEV_SPLIT_SEED}" \
    --precision "${PRECISION}" \
    --seed 42 \
    --output_json "${OUT_DIR}/b3_loveda_full_arm2_sam_unidir_val1669.json"

  # Arm 3: Full bidirectional late re-entry
  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_outer.py" \
    --config "${LOVEDA_CFG}" \
    --expert_a sam3 \
    --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --anchor_ckpt "${s2a_dir}/georecvit_links_best.pt" \
    --freeze_round1_anchor \
    --bidir_sat_recursion \
    --anchor_perturb_prob 0.50 \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${arm3_dir}" \
    --num_rounds 3 \
    --top_m_windows 3 \
    --epochs "${LOVEDA_FULL_S2B_EPOCHS}" \
    --max_train_samples -1 \
    --max_val_samples -1 \
    --dev_val_fraction "${DEV_FRAC}" \
    --dev_split_seed "${DEV_SPLIT_SEED}" \
    --precision "${PRECISION}" \
    --seed 42 \
    --output_json "${OUT_DIR}/b3_loveda_full_arm3_bidir_val1669.json"

  # Matched sparse M=3/9 vs dense M=9/9 latency benchmark across all 3 arms (200-tile timing + full val1669 already saved above)
  for arm in arm1_decoder_only arm2_sam_unidir arm3_bidir; do
    run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/eval_georecvit.py" \
      --config "${LOVEDA_CFG}" \
      --expert_a sam3 \
      --sam3_ckpt "${SAM3_CKPT}" \
      --dinov3_dir "${DINO_SAT_DIR}" \
      --links_ckpt "${CKPT_ROOT}/b3_loveda_full_${arm}/georecvit_links_best.pt" \
      --cache_dir "${CACHE_DIR}" \
      --rounds_list 1 2 3 \
      --windows_list 3 9 \
      --max_val_samples 200 \
      --save_per_tile_cm \
      --strict_ckpt_modules \
      --precision "${PRECISION}" \
      --output_json "${OUT_DIR}/b3_loveda_full_${arm}_eval_m3_m9_val200.json"
  done
}

# -----------------------------------------------------------------------------
# B4: True 3-Arm Stage-1 InnerLink Ablation on OEM 360-train L4 v5.1
#     (no_inner_link vs inner_link random init vs inner_link Stage-1 warm-start)
#     + CSPR-off & SAD-off ablations on the exact same frozen anchor
# -----------------------------------------------------------------------------
run_b4_oem360_inner() {
  echo "=== [B4] True 3-Arm Stage-1 InnerLink + CSPR-off & SAD-off Ablations on OEM 360 (DEV_FRAC=${DEV_FRAC}) ==="
  local inner_dir="${CKPT_ROOT}/b4_oem360_stage1_inner"
  local no_inner_2a="${CKPT_ROOT}/b4_oem360_armA_no_inner_s2a"
  local no_inner_2b="${CKPT_ROOT}/b4_oem360_armA_no_inner_s2b"
  local rand_inner_2a="${CKPT_ROOT}/b4_oem360_armB_rand_inner_s2a"
  local rand_inner_2b="${CKPT_ROOT}/b4_oem360_armB_rand_inner_s2b"
  local warm_inner_2a="${CKPT_ROOT}/b4_oem360_armC_warm_inner_s2a"
  local warm_inner_2b="${CKPT_ROOT}/b4_oem360_armC_warm_inner_s2b"
  local cspr_off_2b="${CKPT_ROOT}/b4_oem360_ablation_cspr_off_s2b"
  local sad_off_2b="${CKPT_ROOT}/b4_oem360_ablation_sad_off_s2b"

  # Stage 1 restricted strictly to OEM 360 train_sub (excludes internal dev split!)
  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_inner.py" \
    --config "${OEM_CFG}" \
    --expert_a sam3 \
    --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${inner_dir}" \
    --max_samples 360 \
    --dev_val_fraction "${DEV_FRAC}" \
    --dev_split_seed "${DEV_SPLIT_SEED}" \
    --epochs 2 \
    --precision "${PRECISION}" \
    --seed 42 \
    --output_json "${OUT_DIR}/b4_oem360_stage1_inner_manifest.json"

  # Arm A: NO InnerLink module (--no_inner_link)
  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_outer.py" \
    --config "${OEM_CFG}" \
    --expert_a sam3 \
    --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --no_inner_link \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${no_inner_2a}" \
    --num_rounds 1 \
    --epochs 4 \
    --max_train_samples 360 \
    --max_val_samples -1 \
    --dev_val_fraction "${DEV_FRAC}" \
    --dev_split_seed "${DEV_SPLIT_SEED}" \
    --precision "${PRECISION}" \
    --seed 42 \
    --output_json "${OUT_DIR}/b4_oem360_armA_no_inner_s2a_val500.json"

  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_outer.py" \
    --config "${OEM_CFG}" \
    --expert_a sam3 \
    --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --no_inner_link \
    --anchor_ckpt "${no_inner_2a}/georecvit_links_best.pt" \
    --freeze_round1_anchor \
    --bidir_sat_recursion \
    --anchor_perturb_prob 0.50 \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${no_inner_2b}" \
    --num_rounds 3 \
    --top_m_windows 3 \
    --epochs 3 \
    --max_train_samples 360 \
    --max_val_samples -1 \
    --dev_val_fraction "${DEV_FRAC}" \
    --dev_split_seed "${DEV_SPLIT_SEED}" \
    --precision "${PRECISION}" \
    --seed 42 \
    --output_json "${OUT_DIR}/b4_oem360_armA_no_inner_s2b_val500.json"

  # Arm B: WITH InnerLink module, RANDOM INIT (same architecture & capacity as Arm C, no Stage-1 ckpt)
  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_outer.py" \
    --config "${OEM_CFG}" \
    --expert_a sam3 \
    --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${rand_inner_2a}" \
    --num_rounds 1 \
    --epochs 4 \
    --max_train_samples 360 \
    --max_val_samples -1 \
    --dev_val_fraction "${DEV_FRAC}" \
    --dev_split_seed "${DEV_SPLIT_SEED}" \
    --precision "${PRECISION}" \
    --seed 42 \
    --output_json "${OUT_DIR}/b4_oem360_armB_rand_inner_s2a_val500.json"

  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_outer.py" \
    --config "${OEM_CFG}" \
    --expert_a sam3 \
    --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --anchor_ckpt "${rand_inner_2a}/georecvit_links_best.pt" \
    --freeze_round1_anchor \
    --bidir_sat_recursion \
    --anchor_perturb_prob 0.50 \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${rand_inner_2b}" \
    --num_rounds 3 \
    --top_m_windows 3 \
    --epochs 3 \
    --max_train_samples 360 \
    --max_val_samples -1 \
    --dev_val_fraction "${DEV_FRAC}" \
    --dev_split_seed "${DEV_SPLIT_SEED}" \
    --precision "${PRECISION}" \
    --seed 42 \
    --output_json "${OUT_DIR}/b4_oem360_armB_rand_inner_s2b_val500.json"

  # Arm C: WITH InnerLink module + Stage-1 WARM-START (identical readout init & seed to Arm B)
  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_outer.py" \
    --config "${OEM_CFG}" \
    --expert_a sam3 \
    --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --inner_ckpt "${inner_dir}/georecvit_links_inner_warmstart.pt" \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${warm_inner_2a}" \
    --num_rounds 1 \
    --epochs 4 \
    --max_train_samples 360 \
    --max_val_samples -1 \
    --dev_val_fraction "${DEV_FRAC}" \
    --dev_split_seed "${DEV_SPLIT_SEED}" \
    --precision "${PRECISION}" \
    --seed 42 \
    --output_json "${OUT_DIR}/b4_oem360_armC_warm_inner_s2a_val500.json"

  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_outer.py" \
    --config "${OEM_CFG}" \
    --expert_a sam3 \
    --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --anchor_ckpt "${warm_inner_2a}/georecvit_links_best.pt" \
    --freeze_round1_anchor \
    --bidir_sat_recursion \
    --anchor_perturb_prob 0.50 \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${warm_inner_2b}" \
    --num_rounds 3 \
    --top_m_windows 3 \
    --epochs 3 \
    --max_train_samples 360 \
    --max_val_samples -1 \
    --dev_val_fraction "${DEV_FRAC}" \
    --dev_split_seed "${DEV_SPLIT_SEED}" \
    --precision "${PRECISION}" \
    --seed 42 \
    --output_json "${OUT_DIR}/b4_oem360_armC_warm_inner_s2b_val500.json"

  # CSPR-off ablation on the exact same Arm C frozen anchor (both ASPP scene_sim & logit residual disabled)
  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_outer.py" \
    --config "${OEM_CFG}" \
    --expert_a sam3 \
    --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --anchor_ckpt "${warm_inner_2a}/georecvit_links_best.pt" \
    --freeze_round1_anchor \
    --bidir_sat_recursion \
    --disable_cspr \
    --anchor_perturb_prob 0.50 \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${cspr_off_2b}" \
    --num_rounds 3 \
    --top_m_windows 3 \
    --epochs 3 \
    --max_train_samples 360 \
    --max_val_samples -1 \
    --dev_val_fraction "${DEV_FRAC}" \
    --dev_split_seed "${DEV_SPLIT_SEED}" \
    --precision "${PRECISION}" \
    --seed 42 \
    --output_json "${OUT_DIR}/b4_oem360_ablation_cspr_off_s2b_val500.json"

  # SAD-off ablation on the exact same Arm C frozen anchor (anchor_perturb_prob=0.0, CSPR enabled)
  run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_outer.py" \
    --config "${OEM_CFG}" \
    --expert_a sam3 \
    --sam3_ckpt "${SAM3_CKPT}" \
    --dinov3_dir "${DINO_SAT_DIR}" \
    --anchor_ckpt "${warm_inner_2a}/georecvit_links_best.pt" \
    --freeze_round1_anchor \
    --bidir_sat_recursion \
    --anchor_perturb_prob 0.0 \
    --cache_dir "${CACHE_DIR}" \
    --save_dir "${sad_off_2b}" \
    --num_rounds 3 \
    --top_m_windows 3 \
    --epochs 3 \
    --max_train_samples 360 \
    --max_val_samples -1 \
    --dev_val_fraction "${DEV_FRAC}" \
    --dev_split_seed "${DEV_SPLIT_SEED}" \
    --precision "${PRECISION}" \
    --seed 42 \
    --output_json "${OUT_DIR}/b4_oem360_ablation_sad_off_s2b_val500.json"
}

# -----------------------------------------------------------------------------
# B5: Full-Split LoveDA SAM 2.1 (val1669) Multi-Seed (42, 123, 2027)
#     with internal dev selection & per-tile CMs
# -----------------------------------------------------------------------------
run_b5_sam2_loveda_full() {
  echo "=== [B5] Full-Split LoveDA SAM 2.1 (val1669) Multi-Seed (${SEEDS}, DEV_FRAC=${DEV_FRAC}) ==="
  for seed in ${SEEDS}; do
    local s2a_dir="${CKPT_ROOT}/b5_loveda_full_sam2_s${seed}_s2a"
    local s2b_dir="${CKPT_ROOT}/b5_loveda_full_sam2_s${seed}_s2b"

    run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_outer.py" \
      --config "${LOVEDA_CFG}" \
      --expert_a sam2 \
      --sam2_dir "${SAM2_DIR}" \
      --dinov3_dir "${DINO_SAT_DIR}" \
      --cache_dir "${CACHE_DIR}" \
      --save_dir "${s2a_dir}" \
      --num_rounds 1 \
      --epochs "${LOVEDA_FULL_ANCHOR_EPOCHS}" \
      --max_train_samples -1 \
      --max_val_samples -1 \
      --dev_val_fraction "${DEV_FRAC}" \
      --dev_split_seed "${DEV_SPLIT_SEED}" \
      --precision "${PRECISION}" \
      --seed "${seed}" \
      --output_json "${OUT_DIR}/b5_loveda_full_sam2_seed${seed}_s2a_r1_val1669.json"

    run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/train_outer.py" \
      --config "${LOVEDA_CFG}" \
      --expert_a sam2 \
      --sam2_dir "${SAM2_DIR}" \
      --dinov3_dir "${DINO_SAT_DIR}" \
      --anchor_ckpt "${s2a_dir}/georecvit_links_best.pt" \
      --freeze_round1_anchor \
      --bidir_sat_recursion \
      --anchor_perturb_prob 0.50 \
      --cache_dir "${CACHE_DIR}" \
      --save_dir "${s2b_dir}" \
      --num_rounds 3 \
      --top_m_windows 5 \
      --epochs "${LOVEDA_FULL_S2B_EPOCHS}" \
      --max_train_samples -1 \
      --max_val_samples -1 \
      --dev_val_fraction "${DEV_FRAC}" \
      --dev_split_seed "${DEV_SPLIT_SEED}" \
      --precision "${PRECISION}" \
      --seed "${seed}" \
      --output_json "${OUT_DIR}/b5_loveda_full_sam2_seed${seed}_s2b_r3m5_val1669.json"

    # Matched sparse M=5/16 vs dense M=16/16 timing sweep
    run_cmd "${PYTHON}" "${REPO_ROOT}/scripts/eval_georecvit.py" \
      --config "${LOVEDA_CFG}" \
      --expert_a sam2 \
      --sam2_dir "${SAM2_DIR}" \
      --dinov3_dir "${DINO_SAT_DIR}" \
      --links_ckpt "${s2b_dir}/georecvit_links_best.pt" \
      --cache_dir "${CACHE_DIR}" \
      --rounds_list 1 2 3 \
      --windows_list 5 16 \
      --max_val_samples 200 \
      --save_per_tile_cm \
      --strict_ckpt_modules \
      --precision "${PRECISION}" \
      --output_json "${OUT_DIR}/b5_loveda_full_sam2_seed${seed}_eval_m5_m16_val200.json"
  done
}

for st in "${STAGES[@]}"; do
  case "${st}" in
    all)
      run_b1_reeval
      run_b2_oem
      run_b2_loveda_cap
      run_b3_loveda320
      run_b3_loveda_full
      run_b4_oem360_inner
      run_b5_sam2_loveda_full
      ;;
    b1_reeval) run_b1_reeval ;;
    b2_oem) run_b2_oem ;;
    b2_loveda_cap) run_b2_loveda_cap ;;
    b3_loveda320) run_b3_loveda320 ;;
    b3_loveda_full) run_b3_loveda_full ;;
    b4_oem360_inner) run_b4_oem360_inner ;;
    b5_sam2_loveda_full) run_b5_sam2_loveda_full ;;
    *)
      echo "Unknown stage '${st}'. Expected one of: b1_reeval, b2_oem, b2_loveda_cap, b3_loveda320, b3_loveda_full, b4_oem360_inner, b5_sam2_loveda_full, all." >&2
      exit 2
      ;;
  esac
done

echo "[track_b] Requested Track B stage(s) completed."
