# GeoRecViT: Bidirectional Heterogeneous Sparse ViT Recursion with Frozen Foundation Experts for Remote Sensing Segmentation

**GeoRecViT** extends latent-space closed-loop multi-agent recursion (inspired by **RecursiveMAS, NeurIPS 2026**) into high-resolution **2D Vision Transformers** for challenging, non-saturated remote sensing semantic segmentation (**OpenEarthMap** and **LoveDA**).

> **Core Scientific Discovery (Spectral-Spatial Orthogonality Paradox & Naive Recursion Failures)**:
> Across both **OpenEarthMap** (97 global regions) and **LoveDA** (Urban ↔ Rural shift), frozen natural-image **SAM 3 `PE-ViT`** (`840.5M`) preserves crisp $1008^2$ boundaries yet suffers severe domain spectral-rank collapse (**effective rank `10.34–10.69`**; similarly **`20.99`** for **SAM 2.1 Hiera-Large**), whereas satellite-pretrained **`DINOv3-ViT-L/16-SAT493M`** (`303.1M`) retains **`3.2×–3.4×` higher rank (`33.1–34.7`)** in a nearly orthogonal subspace (**Top-16 Grassmann overlap `0.013–0.016`**) at the cost of blurry `32×32` patch boundaries. Meanwhile, naive multi-round fixes backfire: homogeneous `B ↔ B` self-recursion degrades on LoveDA (**`-0.26%`** at 12.7% data, **`-0.39%`** at 100% full data), dense `9/9` recursion erodes thin roads (**`-5.66%`**), and joint $R=3$ training corrupts Round-1 anchors (**`-1.52%`**).
> **GeoRecViT** keeps both foundation backbones **100% frozen** (`0.97%–1.72%` trainable adapters; **`2.59–4.63 GB`** peak eval VRAM at $R=5$), bridges orthogonal manifolds via Stage-1 `SpatialOuterLink` + `SpatialInnerLink` (**`54×–67×` Grassmann jump** to `0.842–0.901`, full rank `33.1–38.9`), routes only Top-$M$ native windows via STE (**`66.7%–68.8%`** windowed token savings, **`2.42×`** avg. speedup at $R=3$, **`0.00000`** inactive drift), and enables **bidirectional closed-loop dialogue (`A ↔ B`)** trained via decoupled Stage 2a → 2b + **CSPR** + **SAD**.

---

## Verified Experimental Highlights (100% Real JSON Logs in [`results/`](results/))

### 1. OpenEarthMap (8 Classes, 97 Global Regions — 12% Split & 100% Full Official `val500`)

| Method / Communication Topology | Split | `val100` mIoU | `val100` 4px Bnd | **Full `val500` mIoU** | **Full `val500` 4px Bnd** | Key Finding |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **CAFe-DINO** (DINOv3 OVSS) | Published | — | — | `39.60` | — | Single-pass DINOv3 baseline |
| **SegEarth-OV3** (SAM 3 OVSS) | Published | — | — | `42.90` | — | Single-pass SAM 3 baseline |
| Baseline 0: SAM 3 Zero-Shot (`sem` / `dual`) | 0% | `21.54` / `27.67` | — | — | — | Severe RS domain shift |
| Baseline 1a: Frozen SAM 3 Alone (`A`, v5.1 ASPP) | 12% (360) | `48.92` | `30.21` | — | — | Low spectral rank (`10.34`) |
| Homogeneous SAM 3 Self-Rec. (`A ↔ A`, $R=3$) | 12% (360) | `49.04` *(+0.12)* | `30.11` | — | — | Active-win `43.76 → 43.91%` |
| Baseline 1b: Frozen DINOv3-SAT Alone (`B`, ASPP) | 12% (360) | `55.92` | `31.43` | `54.73` | `30.10` | High rank, blurry `32²` edges |
| Homogeneous DINOv3-SAT (`B ↔ B`, $R=3$) | 12% (360) | `56.01` *(+0.09)* | `31.52` | `54.80` *(+0.07)* | `30.18` | Marginal single-expert gain |
| **GeoRecViT (SAM 3) Full Bidir (`A ↔ B`, $R=3$)** | 12% (360) | **`62.11`** *(+0.09)* | **`39.29`** *(+0.12)* | **`59.92`** (`59.94` Unidir) | **`37.48`** | **`+6.19%` mIoU & `+7.86%` Bnd over `B`** |
| **GeoRecViT (SAM 3) + 3-View Flip TTA** | 12% (360) | **`63.44`** | — | — | — | `63.35 → 63.42 → 63.44%` |
| **100% Full-Split: DINOv3-SAT Alone (`B`) / `B ↔ B`** | **100% (3,000)** | — | — | `59.67` / `59.76` | `33.98` / `34.12` | Converged 4-ep pure DINOv3 |
| **100% Full-Split: GeoRecViT v5.1 (Anchor / Bidir $R=3$)** | **100% (3,000)** | — | — | **`64.06` / `64.05`** | **`40.91`** *(40.77→40.91)* | **`+4.39%` mIoU & `+6.93%` Bnd over `B`** |
| **100% Full-Split: GeoRecViT v5.1 Bidir + 3-View TTA** | **100% (3,000)** | — | — | **`65.40`** | **`42.82`** *(42.65→42.82)* | **`+22.5%` over SegEarth-OV3, `+25.8%` over CAFe-DINO!** |

---

### 2. LoveDA (7 Classes, Severe Urban ↔ Rural Shift — 12.7% Split & 100% Full Official `val1669`)

| Method / Topology | Split | mIoU ($R=1 \to 3$) | 4px Bnd (%) | Active-Win (%) | `building` | `road` | `barren` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SegEarth-OV3** (SAM 3 OVSS) | Published | `47.40` | — | — | — | — | — |
| Baseline 1a: SAM 3 Alone (`A`, v5.1) / `A ↔ A` | 12.7% (320) | `42.28 → 42.50` *(+0.22)* | `26.95 → 27.25` | `37.04 → 37.41` | `60.62` | `57.34` | `13.08` |
| Baseline 1b: DINOv3-SAT Alone (`B`) | 12.7% (320) | `50.82` | `26.82` | — | `62.24` | `59.19` | `25.21` |
| Homogeneous DINOv3-SAT (`B ↔ B`, $R=3$) | 12.7% (320) | `50.82 → 50.56` **(-0.26 ❌)** | `27.03` | `42.98 → 42.59` | `62.25` | `59.22` | `25.47` |
| GeoRecViT v5 Full Bidir (`A ↔ B`, $R=3$) | 12.7% (320) | `49.87 → 50.21 → 50.41` *(+0.54, **2.35×** Unidir)* | `28.07 → 28.88` *(+0.81)* | `46.57 → 47.18` | `64.24` | `63.82` | `30.18` |
| **GeoRecViT v5.1 ASPP Stage 2a (`B → A`)** | 12.7% (320) | **`51.11`** *(beats `B` +0.29)* | **`30.31`** *(+3.49 vs `B`)* | — | — | — | — |
| **100% Full-Split: DINOv3-SAT `B` / `B ↔ B`** (`val1669`) | **100% (2,522)** | `52.08` / `51.69` **(-0.39 ❌)** | `27.66` / `28.00` | `45.47 → 45.06` | — | — | — |
| **100% Full-Split: GeoRecViT v5.1** (`val1669`) | **100% (2,522)** | **`52.68`** *(+0.60 vs `B`, +5.28 vs OV3)* | **`29.12`** *(28.60→29.12)* | — | **`66.41`** | **`61.43`** | **`31.98`** |

---

### 3. Backbone Replacement & Cross-Architecture Generalization (Replacing SAM 3 & DINOv3-SAT)

| Replaced Frozen Expert Pairing | Architecture / Dims / DETR | OEM `val100` ($R=1\to 3$) | OEM `val500` | LoveDA `val200` ($R=1\to 3$) | L4 Latency | Peak VRAM ($R=5$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Replace Expert A: SAM 2.1 Hiera-Large (`224M`) Alone** | Hiera Pyramid `576d`, **Zero DETR** | `40.09` *(Bnd 24.95)* | — | `43.30` *(Bnd 24.06)* | `127.3 ms` | — |
| **GeoRecViT (SAM 2.1 ↔ DINOv3-SAT) Full Bidir** | **`576d ↔ 1024d`, Zero DETR, $M=5/16$** | **`60.62→60.68→60.74`** *(Bnd 37.55)* | **`58.70→58.74→58.78`** | **`52.21→52.36→52.45`** *(Bnd 28.45, Act 45.05→45.47)* | **`308.4 ms`** *(2.6× faster)* | **`2.59 GB`** |
| **Replace Expert B: DINOv3-LVD-1689M** Alone (`B_nat`) | Natural-Image Twin (`1024d`) | `56.36` *(Bnd 31.83)* | — | — | — | — |
| **GeoRecViT (SAM 3 + DINOv3-LVD-1689M)** Stage 2a | `1024d ↔ 1024d` | **`62.39`** *(+6.03, Bnd **39.69** +7.86)* | — | — | `581.5 ms` | `4.63 GB` |

---

### 4. Key Ablations & Zero-Retraining Appendices A–F

- **Test-Time Depth Extrapolation ($R=1 \to 5$, trained at $R=3$)**: Strictly monotonic all 5 rounds on LoveDA(SAM 2.1): **`51.23 → 51.35 → 51.45 → 51.51 → 51.58%`** (`+0.35%` mIoU, Active-Win `44.53 → 45.00%` `+0.47%`, 4px Bnd `28.41 → 28.52%`); 100%-train OEM(SAM 3) 4px Bnd climbs monotonically `40.45 → 40.48 → 40.54 → 40.54 → 40.56%`.
- **4-Mode Routing Strategy Ablation (LoveDA SAM 2.1, zero retraining)**: `Hybrid STE` (**`+0.22%`** mIoU / **`+0.38%`** active-win) beats `Disagreement-only` (`+0.21%` / `+0.37%`), `Entropy-only` (`+0.14%` / `+0.29%`), and `Random` (`+0.14%` / `+0.28%`).
- **LoveDA Separate Domain Breakdown (200 Urban / 200 Rural)**: Urban `56.23 → 56.42%` (`+0.19%`), harder **Rural `46.00 → 46.39%` (`+0.39%`, 2× larger recursive gain!)**.
- **Stage-1 InnerLink Ablation under Bidirectional $R=3$**: Omitting Stage-1 shrinks OEM recursive gain 3× (`+0.03%` vs `+0.09%`) and causes 4px boundary drop (`39.10 → 39.03%`, `-0.07%` vs `+0.12%` with Stage-1).
- **RecursiveMAS Fig. 7 Mirror (Active-Window 2D Distribution Alignment, $R=1\to 3$)**: LoveDA(SAM 2.1) L2 `0.3397 → 0.3387 → 0.3380`, KL `0.393 → 0.390 → 0.388`, 2D centroid shift **`0.0551 → 0.0514 → 0.0486` (`-11.7%`)**; Pixel-level correction panel (`val_idx=119`): **`8,478` fixed vs `251` broken (`33.8:1` fix ratio)**.

---

## Quickstart & Reproducibility

```bash
# 1. Local CPU Unit Tests (<5s, zero downloads; tests SAM 3, SAM 2.1, STE, CSPR, SAD, Bidir A<->B)
pip install -e . --no-deps
PYTHONPATH=. python3 tests/test_georecvit_unit.py

# 2. Train with SAM 3 (default) OR plug-and-play SAM 2.1 Hiera-Large (`--expert_a sam2`)
python3 scripts/train_inner.py --config configs/openearthmap.yaml \
  --expert_a sam2 --sam2_dir /content/georecvit_cache/weights/sam2.1-hiera-large \
  --dinov3_dir /content/georecvit_cache/weights/dinov3-vitl16-pretrain-sat493m

python3 scripts/train_outer.py --config configs/openearthmap.yaml \
  --expert_a sam2 --sam2_dir /content/georecvit_cache/weights/sam2.1-hiera-large \
  --dinov3_dir /content/georecvit_cache/weights/dinov3-vitl16-pretrain-sat493m \
  --anchor_ckpt /content/georecvit_cache/ckpts/stage2a/georecvit_links_best.pt \
  --freeze_round1_anchor --bidir_sat_recursion --anchor_perturb_prob 0.50 \
  --num_rounds 3 --top_m_windows 5

# 3. Zero-Retraining Appendices A-F (R=1..5 extrapolation, routing ablation, Urban/Rural, VRAM, panels, Fig-7 embeddings)
python3 scripts/eval_appendix.py --config configs/loveda.yaml \
  --expert_a sam2 --sam2_dir /content/georecvit_cache/weights/sam2.1-hiera-large \
  --dinov3_dir /content/georecvit_cache/weights/dinov3-vitl16-pretrain-sat493m \
  --links_ckpt /content/georecvit_cache/ckpts/bidir/georecvit_links_best.pt \
  --bidir_sat_recursion --top_m_windows 5 --output_dir results/appendix_loveda_sam2
```
