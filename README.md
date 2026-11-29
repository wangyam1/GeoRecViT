# GeoRecViT: Bidirectional Heterogeneous Sparse ViT Recursion with Frozen Foundation Experts for Remote Sensing Segmentation

**GeoRecViT** extends latent-space closed-loop multi-agent recursion (inspired by **RecursiveMAS, NeurIPS 2026**) into high-resolution **2D Vision Transformers** for remote sensing semantic segmentation (**OpenEarthMap** and **LoveDA**).

> **Audited Core Findings (Strictly Synced with `paper/main.tex` & Verified JSON Logs in [`results/`](results/))**:
> - **Spectral--Spatial Complementarity**: Across 20 validation tiles on **OpenEarthMap** (97 global regions) and **LoveDA** (Urban ↔ Rural shift), frozen natural-image **SAM 3 `PE-ViT`** (`840.51M`) preserves crisp $1008^2$ boundaries yet exhibits concentrated variance (**effective rank `10.34–10.69`**; **`20.99`** for **SAM 2.1 Hiera-Large**'s `212.70M` frozen vision encoder), whereas satellite-pretrained **`DINOv3-ViT-L/16-SAT493M`** (`303.13M`) retains **`3.2×–3.4×` higher effective rank (`34.06–34.65` on `72×72`; `33.11` on `64×64`)** in a nearly orthogonal subspace (**Top-16 Grassmann overlap `0.0134–0.0160`**) at coarser $32^2$ patch resolution.
> - **Parameter & Memory Footprint**: Both foundation backbones stay **100% frozen** — trainable adapters are **`0.96%–1.80%`** of total parameters for SAM 3 (up to `20.92M / 1,164.56M` in v5.1 Bidir; `13.55M` unfrozen in Stage 2b) and **`2.96%`** for SAM 2.1 (`15.76M` OEM / `15.75M` LoveDA out of `531.59M / 531.58M`; `10.75M / 10.74M` unfrozen in Stage 2b; `212.70M` frozen encoder from the `224.4M` full checkpoint). Peak eval VRAM at $R=5$ on L4 (`val120`) is **`2.59 GiB`** (SAM 2.1) and **`4.63 GiB`** (SAM 3).
> - **Sparse Routing & Measured Efficiency**: STE native-window routing skips **`66.7%`** (`M=3/9`, SAM 3) or **`68.8%`** (`M=5/16`, SAM 2.1) of windowed tokens per recursive round with **`0.00000`** native logit-grid drift outside active windows. Directly measured sparse (`M=3/9`) vs. dense (`M=9/9`) end-to-end speedup at $R=3$ on T4 (with cached early trunks) is **`1.11×–1.12×`** (OEM `2307.8` vs. `2571.0 ms`; LoveDA `2225.5` vs. `2491.1 ms`) while limiting thin-road erosion (`-1.58%` vs. `-5.66%`). Relative to an *analytical* un-cached $3\times R_1$ full re-pass baseline, measured $R=3$ ratios are **`2.20×–2.50×`** (SAM 3) and **`1.53×–1.54×`** (SAM 2.1).
> - **Separating Single-Pass Fusion from Multi-Round Recursion**: Single-pass dual-expert fusion ($B \to A$, Stage 2a) delivers the dominant gain (**`64.06%`** single-view / **`65.40%`** 3-view TTA on OEM `val500`; **`52.68%`** on LoveDA `val1669`). Multi-round bidirectional recursion ($R=1\to 3$) is **regime-dependent**: it improves monotonically across both tasks with **SAM 2.1** (OEM `val100` `60.62→60.74%`, `val500` `58.70→58.78%`; LoveDA `val200` `52.21→52.45%`) and on **SAM 3 v5 non-ASPP** anchors (LoveDA `49.87→50.41%`, `+0.54%` mIoU, `+0.81%` 4px Bnd), whereas on stronger **v5.1 ASPP** anchors it sharpens 4px boundaries (`40.77→40.91%` OEM `val500`; `28.60→29.12%` LoveDA `val1669`) while global mIoU stays flat on OEM (`64.06→64.05%`; TTA `65.40→65.39%`) and drops on LoveDA (`52.68→52.09%`, `val400` TTA `52.82→52.21%`, 12.7% v5.1 `51.11→50.41%`).

---

## Verified Experimental Results (Every Row Matches a Raw JSON Log in [`results/`](results/))

### 1. OpenEarthMap (8 Classes, 97 Global Regions — Controlled 12% & Full 100% `val500`)

> Published training-free open-vocabulary methods (`CAFe-DINO` `39.60%`, `SegEarth-OV3` `42.90%` on `val500`) use **zero target masks** and serve strictly as zero-shot literature context, not supervised baselines.

| Method / Topology (Version) | Train Split | Round | Trainable (S2b) | `val100` mIoU | `val100` 4px Bnd | **Full `val500` mIoU** | **Full `val500` 4px Bnd** | `val500` Act-Win |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *CAFe-DINO / SegEarth-OV3 (Training-Free OVSS)* | 0 (OVSS) | $R=1$ | — / 0 | — | — | `39.60` / `42.90` | — | — |
| Baseline 0: SAM 3 Zero-Shot (`sem` / `dual`) | 0% | $R=1$ | 0 | `21.54` / `27.67` | — | — | — | — |
| Baseline 1a: Frozen SAM 3 Alone (`A`, v5.1) | 360 (12%) | $R=1$ | `4.73M` | `48.92` | `30.21` | — | — | — |
| Homogeneous SAM 3 Self-Rec. (`A ↔ A`, v5.1, $M=3/9$) | 360 (12%) | $R=3$ | `9.69M` (`5.49M`) | `49.04` *(+0.12)* | `30.11` | — | — | — |
| Baseline 1b: Frozen DINOv3-SAT Alone (`B`)* | 360 (12%) | $R=1$ | `3.74M` | `55.92` | `31.43` | `54.73` | `30.10` | — |
| Homogeneous DINOv3-SAT (`B ↔ B`, $M=3/9$)* | 360 (12%) | $R=3$ | `10.28M` (`6.54M`) | `56.01` *(+0.09)* | `31.52` | `54.80` *(+0.07)* | `30.18` | `50.07` *(+0.10)* |
| GeoRecViT Stage 2a Anchor (`B → A`, v3/v5 no ASPP) | 360 (12%) | $R=1$ | `6.98M` | `62.02` | `39.17` | `59.83` | `37.45` | `57.13` |
| GeoRecViT Unidir. Stage 2b (v3, $M=3/9$) | **400** (13.3%) | $R=3$ | `11.22M` (`4.76M`) | `62.11` *(+0.09)* | — | **`59.94`** *(+0.11)* | — | `55.17` *(+0.07)* |
| GeoRecViT Unidir. + 3-View TTA (v3, $R=1$ / $R=3$) | **400** (13.3%) | $R=1/3$ | `11.22M` | *`63.35` / `63.44`* | — | — | — | — |
| **GeoRecViT Full Bidir. (`A ↔ B`, v5, $M=3/9$)** | 360 (12%) | $R=3$ | `20.00M` (`13.55M`) | **`62.11`** *(+0.09)* | **`39.29`** *(+0.12)* | `59.92` *(+0.09)* | **`37.48`** *(+0.03)* | **`57.24`** *(+0.11)* |
| 100% Full-Split: DINOv3-SAT (`B` & `B ↔ B`)† | **3,000** | $R=1/3$ | `3.74M` / `10.28M` | — | — | *Missing JSON (`P2-1`)* | — | — |
| **100% Full-Split: GeoRecViT v5.1 Stage 2a Anchor** | **3,000** | **$R=1$** | `7.90M` | — | — | **`64.06`** | `40.77` | `61.61` |
| **100% Full-Split: GeoRecViT v5.1 Bidir. ($M=3/9$)** | **3,000** | **$R=3$** | `20.92M` (`13.55M`) | — | — | `64.05` *(-0.01)* | **`40.91`** *(+0.14)* | `61.62` *(+0.01)* |
| **100% Full-Split: GeoRecViT v5.1 + 3-View TTA ($R=1$)** | **3,000** | **$R=1$** | `20.92M` | — | — | *`65.40`* | *`42.65`* | *`63.02`* |
| **100% Full-Split: GeoRecViT v5.1 + 3-View TTA ($R=3$)** | **3,000** | **$R=3$** | `20.92M` | — | — | *`65.39`* *(-0.01)* | *`42.82`* *(+0.17)* | *`63.05`* *(+0.03)* |

*\*Explicit `train_samples` / `val_samples` logged in JSON; pre-patch `train_outer.py` logs did not persist split manifests (now logged automatically in `train_manifest.json`). †Raw JSON logs for 100%-train OEM `B` and `B ↔ B` are absent from `results/` and therefore omitted rather than reported unverified; reproduce via `bash scripts/run_p2_suite.sh --stage p2_1`.*

---

### 2. LoveDA (7 Classes, Urban ↔ Rural Shift — Controlled 12.7% & Full 100% `val1669` / `val400`)

Versions (`v3`, `v5`, `v5.1`), rounds (`R=1` vs. `R=3`), and validation splits (`val200`, `val1669`, `val400`) are strictly separated.

| Method / Topology (Version) | Split (Tr / Val) | Round | Trainable (S2b) | mIoU | 4px Bnd | Active-Win | `building` | `road` | `barren` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *SegEarth-OV3 (SAM 3 Training-Free OVSS)* | 0 / Val | $R=1$ | 0 | `47.40` | — | — | — | — | — |
| Baseline 0: SAM 3 Zero-Shot (`sem` / `dual`) | 0 / `val200` | $R=1$ | 0 | `36.31` / `34.72` | — | — | `53.85` | `55.22` | `15.73` |
| Baseline 1a: Frozen SAM 3 Alone (`A`, v3) | 320 / `val200` | $R=1$ | `3.81M` | `37.95` | — | — | `62.52` | `55.91` | `5.26` |
| Baseline 1a: Frozen SAM 3 Alone (`A`, v5.1) | 320 / `val200` | $R=1$ | `4.73M` | `42.28` | `26.95` | — | `64.76` | `58.49` | `15.10` |
| Homogeneous SAM 3 (`A ↔ A`, v5.1, $M=3/9$) | 320 / `val200` | $R=3$ | `9.69M` (`5.48M`) | `42.50` *(+0.22)* | `27.25` *(+0.30)* | `37.04 → 37.41` | `64.93` | `58.48` | `16.58` |
| Baseline 1b: Frozen DINOv3-SAT Alone (`B`)* | 320 / `val200` | $R=1$ | `3.74M` | `50.82` | `26.82` | — | `62.24` | `59.19` | `25.21` |
| Homogeneous DINOv3-SAT (`B ↔ B`, $M=3/9$)* | 320 / `val200` | $R=3$ | `10.28M` (`6.54M`) | `50.56` *(-0.26)* | `27.03` *(+0.21)* | `42.98 → 42.59` | `62.25` | `59.22` | `25.47` |
| GeoRecViT Stage 2a (`B → A`, v3 no ASPP) | 320 / `val200` | $R=1$ | `6.98M` | `49.87` | `28.07` | — | `63.80` | `63.83` | `27.08` |
| GeoRecViT Unidir. Stage 2b (v3, $M=3/9$) | **360** / `val200` | $R=3$ | `11.21M` (`4.76M`) | `50.10` *(+0.23)* | — | `45.39 → 45.57` | `64.04` | `63.02` | `30.99` |
| GeoRecViT Full Bidir. (`A ↔ B`, **v5** no ASPP) | 320 / `val200` | $R=3$ | `20.00M` (`13.55M`) | `49.87 → 50.41` *(+0.54)* | `28.07 → 28.88` *(+0.81)* | `46.57 → 47.18` | `64.24` | `63.82` | `30.18` |
| **GeoRecViT Stage 2a (`B → A`, v5.1 ASPP)** | 320 / `val200` | **$R=1$** | `7.90M` | **`51.11`** | **`30.31`** | `46.77` | `64.43` | **`64.61`** | **`37.10`** |
| GeoRecViT Full Bidir. (`A ↔ B`, **v5.1** ASPP) | 320 / `val200` | **$R=3$** | `20.92M` (`13.55M`) | `51.11 → 50.41` *(-0.70)* | `30.31 → 29.54` *(-0.77)* | `46.77 → 45.71` | **`65.32`** | `64.42` | `33.70` |
| 100% Full-Split: DINOv3-SAT Alone (`B`)* | 2,522 / `val1669` | $R=1$ | `3.74M` | `52.08` | `27.66` | — | `61.13` | `58.33` | `27.67` |
| 100% Full-Split: DINOv3-SAT (`B ↔ B`, $M=3/9$)* | 2,522 / `val1669` | $R=3$ | `10.28M` (`6.54M`) | `51.69` *(-0.39)* | `28.00` *(+0.34)* | `45.47 → 45.06` | `61.55` | `58.10` | `24.71` |
| **100% Full-Split: GeoRecViT v5.1 Anchor** | 2,522 / `val1669` | **$R=1$** | `20.92M` ckpt | **`52.68`** | `28.60` | **`49.75`** | `66.38` | `60.56` | **`31.98`** |
| **100% Full-Split: GeoRecViT v5.1 Bidir. ($M=3/9$)** | 2,522 / `val1669` | **$R=3$** | `20.92M` (`13.55M`) | `52.09` *(-0.59)* | **`29.12`** *(+0.52)* | `48.65` *(-1.10)* | **`66.41`** | **`61.43`** | `30.05` |
| 100% Full-Split: GeoRecViT v5.1 + 3-View TTA ($R=1$) | 2,522 / `val400` | **$R=1$** | `20.92M` | *`52.82`* | *`28.89`* | *`49.87`* | *`67.42`* | *`60.82`* | *`30.87`* |
| 100% Full-Split: GeoRecViT v5.1 + 3-View TTA ($R=3$) | 2,522 / `val400` | **$R=3$** | `20.92M` | *`52.21`* *(-0.61)* | *`29.48`* *(+0.59)* | *`48.97`* *(-0.90)* | *`67.43`* | *`61.79`* | *`28.93`* |

---

### 3. Backbone Replacement & Cross-Architecture Generalization (SAM 2.1 & DINOv3-LVD-1689M)

| Replaced Frozen Expert Pairing | Dims / DETR / Trainable | OEM `val100` ($R=1\to 3$) | OEM `val500` | LoveDA `val200` ($R=1\to 3$) | L4 Latency | Peak VRAM ($R=5$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SAM 2.1 Hiera-Large Enc. (`212.7M` of `224.4M`) Alone** | `576d`, Zero DETR, `3.90M` | `40.09` *(Bnd `24.95`)* | — | `43.30` *(Bnd `24.06`)* | `127.3 / 127.6 ms` | — |
| GeoRecViT (SAM 2.1 + DINOv3-SAT) Stage 2a (`R=1`) | `576d ↔ 1024d`, Zero DETR, `5.42M` | `60.62` *(Bnd `37.50`)* | `58.70` *(R1 of Bidir)* | `52.21` *(Bnd `28.33`)* | `158.0 / 158.1 ms` | — |
| **GeoRecViT (SAM 2.1 ↔ DINOv3-SAT) Full Bidir ($M=5/16$)** | **`15.76M` OEM / `15.75M` LoveDA (`2.96%`)** | **`60.62→60.68→60.74`** *(Bnd `37.55`)* | **`58.70→58.74→58.78`** *(Bnd `36.03→36.08`)* | **`52.21→52.36→52.45`** *(Bnd `28.45`, Act `45.05→45.47`)* | **`308.4 / 309.0 ms`** | **`2.59 GiB`** *(LoveDA `val120`)* |
| **DINOv3-LVD-1689M Alone (`B_nat`, `303.1M`)*** | `1024d` Natural, `3.74M` (`1.22%`) | `56.36` *(Bnd `31.83`)* | `55.46` *(Bnd `30.26`)* | — | `48.0 / 48.6 ms` | — |
| **GeoRecViT (SAM 3 + DINOv3-LVD-1689M) Stage 2a (`R=1` only)** | `1024d ↔ 1024d`, v5.1, `7.90M` | **`62.39`** *(+6.03, Bnd **`39.69`** +7.86)* | — | — | `581.5 ms` | — *(not run at $R=5$)* |

---

### 4. Key Ablations, Appendices A–F (`val120`), & Known Protocol Scope

- **PCA Subspace Compatibility (`analyze_pca.py`, 20 val tiles)**: `OuterLink` alone (no target skip) gives effective rank `7.12` (OEM SAM 3) / `11.57` (LoveDA SAM 3) / `17.15` (OEM SAM 2.1) and $\Omega_{16} = 0.2540 / 0.3117 / 0.2610$; the Stage-1 fused input $\Phi_{\mathrm{in}}(F_{\mathrm{pe}}^{\mathrm{mid}} + \Psi_{B\to A}(F_{\mathrm{sat}}))$ (which includes the $F_{\mathrm{pe}}^{\mathrm{mid}}$ target skip) maintains rank `33.12–38.89` and $\Omega_{16} = 0.8417\text{–}0.9011$.
- **Decoupled Training & Sparse-vs-Dense Pareto (T4 fp16, `val100`)**: On OEM v2 (`160` train), joint $R=3$ from scratch drops `-1.52%` (`55.73%` vs. Stage 2a `57.25%`), while decoupled $M=3/9$ (`57.43%`, `2307.8 ms`) matches dense $M=9/9$ (`57.43%`, `2571.0 ms`, **`1.11×` faster**). On LoveDA v3 (`val100`), dense $M=9/9$ (`2491.1 ms`) lifts barren `+7.62%` while eroding thin roads `-5.66%` (`60.68→55.02%`), whereas sparse $M=3/9$ (`2225.5 ms`, **`1.12×` faster**) limits road drop to `-1.58%`.
- **Stage-1 InnerLink Ablation**: In archived logs, `w/o Stage-1 InnerLink` ran on v5.1 L4 bf16 (`62.26→62.28→62.29%`, `786.7 ms`, Bnd `39.10→39.09%` Ep1 best / `39.03%` tied Ep2) while the available `with InnerLink` 360-train control ran on v5 T4 fp16 (`62.02→62.11%`, `2463.4 ms`). A clean matched L4 v5.1 rerun is provided in **`P2-2`** (`scripts/run_p2_suite.sh --stage p2_2`).
- **Appendices A & B (`val120`, 120 strided tiles)**:
  - *Depth Extrapolation ($R=1\to 5$, trained at $R=3$)*: LoveDA (SAM 2.1, $M=5/16$) climbs monotonically across all 5 rounds (`mIoU` `51.23→51.35→51.45→51.51→51.58%`, `4px Bnd` `28.41→28.52%`, `Act-Win` `44.53→45.00%`); 100%-train OEM (SAM 3 v5.1, $M=3/9$) improves `4px Bnd` (`40.45→40.48→40.54→40.54→40.56%`) with flat `mIoU` (`62.37→62.37%`) and slightly declining `Act-Win` (`61.01→60.97%`, `-0.04%`).
  - *4-Mode Routing ($\Delta_{R1\to 3}$, zero retraining)*: `Hybrid STE` leads on LoveDA mIoU (`+0.22%`), LoveDA Act-Win (`+0.38%`), and OEM Bnd (`+0.09%`), while `Entropy-only` leads on LoveDA Bnd (`+0.09%`), OEM mIoU (`+0.01%`), and OEM Act-Win (`+0.01%`).
- **Appendix C (LoveDA Separate Domain Splits, SAM 2.1, $n=200$ each)**: Urban `56.23 → 56.42%` (`+0.19%`), harder Rural `46.00 → 46.39%` (`+0.39%`).
- **Appendix E (Error-Correction Panels, `val120`, all 4 indices `0, 39, 79, 119`)**: 3 of 4 uniformly sampled tiles per dataset have negative net fixed pixels (4-tile totals: OEM `-3,721` px, single positive `val_idx=39` `+801` px; LoveDA `-3,848` px, single positive `val_idx=119` `+8,227` px). Full-resolution border flips (`2–69` px) arise from bilinear logit upsampling across nearest-neighbor active-window boundaries; native logit-grid drift is strictly `0.00000`.
- **Appendix F (Descriptive Active-Window Distribution Alignment, `val120`)**: LoveDA SAM 2.1 (`n=536`, archived log used `3×3` pooling — fixed to native `4×4` + `window_tile_ids` in `eval_appendix.py`): L2 `0.33975→0.33804`, KL `0.39308→0.38839`, 2D centroid shift `0.05508→0.04863` (`-11.7%`). OEM 100% SAM 3 (`n=665`): L2 `0.14907→0.14874`, KL `0.10893→0.10811`, while 2D centroid shift increases `+4.0%` (`0.00900→0.00936`). Reported descriptively (no window-level significance claimed due to within-tile clustering).

---

## Reproducibility Safeguards, Unit Tests, & P2 GPU Suite

### 1. Strict Split Safeguards & Automatic Manifest Logging
- **No Silent LoveDA Val-Fallback During Training**: `build_rs_datasets(..., allow_val_fallback=False)` raises `FileNotFoundError` if local LoveDA `Train/` pairs are missing (instead of silently falling back to `val_pairs[:4]`). Always extract official `Train.zip` (`DOWNLOAD_LOVEDA_TRAIN=1 python3 scripts/setup_colab_env.py`) before training; val-only evaluation scripts pass `allow_val_fallback=True` explicitly.
- **Deterministic Split Manifests & Per-Image Metrics**: `georecvit/utils/repro.py` provides `build_dataset_manifest` (logging `train_samples`, `val_samples`, `train_ids_sha256`, `val_ids_sha256`, sample ID previews, `train_val_overlap_count` asserted `== 0` in training, `gpu_name`, `torch_version`, `git_commit`) and `compute_per_image_miou`:
  - `scripts/train_inner.py` writes `<save_dir>/stage1_inner_manifest.json`.
  - `scripts/train_outer.py` preserves backward-compatible `<save_dir>/train_history.json` AND writes `<save_dir>/train_manifest.json` with best-epoch `per_image_by_round_mIoU` & `per_image_by_round_bnd_mIoU`.
  - `scripts/train_dinov3_baseline.py`, `scripts/eval_georecvit.py`, and `scripts/eval_appendix.py` log split manifests and per-image mIoU vectors (with exact native `num_windows` = `9` for SAM 3 / `16` for SAM 2.1, and `grid_hw` + `window_tile_ids` in Appendix F).

### 2. Local CPU Unit Tests (`8/8` Tests, `<5s`, Zero Downloads)

`tests/test_georecvit_unit.py` includes a standalone runner (`if __name__ == "__main__":`) covering 8 CPU-only tests:
1. `test_sparse_window_gather_scatter_exact` — native window gather/scatter reversibility & autograd
2. `test_uncertainty_router_budget_and_mask` — STE uncertainty router scores, mask coverage, and budget override
3. `test_georecvit_inner_and_outer_end_to_end` — SAM 3 Stage 1, Stage 2a/2b, CSPR, SAD, checkpoint round-trip, metrics
4. `test_dinov3_only_and_b2b_self_recursion` — DINOv3 single-pass `B` and homogeneous `B ↔ B` recursion
5. `test_georecvit_bidirectional_a2b_recursion` — SAM 3 bidirectional `A ↔ B` gradient flow & `0.0` inactive drift
6. `test_sam2_576d_4x4_window_routing_and_zero_native_drift` — SAM 2.1 `576d ↔ 1024d`, zero-DETR, `4×4=16` window routing (`M=5/16 = 0.3125`), and exact `0.0` native-grid drift
7. `test_loveda_missing_train_raises_without_fallback` — verifies `FileNotFoundError` when `Train/` is missing (`allow_val_fallback=False`) vs. explicit `allow_val_fallback=True`
8. `test_repro_manifest_and_per_image_miou` — verifies split overlap detection (`>0` vs. `0`) and exact per-image mIoU calculations

```bash
pip install -e . --no-deps
PYTHONPATH=. python3 tests/test_georecvit_unit.py
```

### 3. Training, Appendix Evaluation, & P2 GPU Suite (`scripts/run_p2_suite.sh`)

```bash
# Train with SAM 3 (default) OR plug-and-play SAM 2.1 Hiera-Large (`--expert_a sam2`)
python3 scripts/train_inner.py --config configs/openearthmap.yaml \
  --expert_a sam2 --sam2_dir /content/georecvit_cache/weights/sam2.1-hiera-large \
  --dinov3_dir /content/georecvit_cache/weights/dinov3-vitl16-pretrain-sat493m

python3 scripts/train_outer.py --config configs/openearthmap.yaml \
  --expert_a sam2 --sam2_dir /content/georecvit_cache/weights/sam2.1-hiera-large \
  --dinov3_dir /content/georecvit_cache/weights/dinov3-vitl16-pretrain-sat493m \
  --anchor_ckpt /content/georecvit_cache/ckpts/stage2a/georecvit_links_best.pt \
  --freeze_round1_anchor --bidir_sat_recursion --anchor_perturb_prob 0.50 \
  --num_rounds 3 --top_m_windows 5

# Zero-Retraining Appendices A-F (native grid pooling + tile IDs + per-image mIoU; use --max_val_samples -1 for full split)
python3 scripts/eval_appendix.py --config configs/loveda.yaml \
  --expert_a sam2 --sam2_dir /content/georecvit_cache/weights/sam2.1-hiera-large \
  --dinov3_dir /content/georecvit_cache/weights/dinov3-vitl16-pretrain-sat493m \
  --links_ckpt /content/georecvit_cache/ckpts/bidir/georecvit_links_best.pt \
  --bidir_sat_recursion --top_m_windows 5 --max_val_samples -1 \
  --output_dir results/appendix_loveda_sam2_val1669

# Run selective P2 GPU experiments (P2-1 through P2-7 from paper/audit/audit_report.md)
bash scripts/run_p2_suite.sh --stage p2_1              # Recover OEM 100% B & B<->B logs
bash scripts/run_p2_suite.sh --stage p2_2,p2_3         # Matched Stage-1 ablation + full-split Appendices A-F
bash scripts/run_p2_suite.sh --stage all --dry-run     # Inspect all P2-1..P2-7 commands
```
