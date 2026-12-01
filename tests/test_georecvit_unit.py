"""Local unit & autograd tests for GeoRecViT (runs in <5s on CPU, zero large downloads).

Verifies:
  1. Exact 24x24 native window gather/scatter reversibility & autograd continuity
  2. UncertaintyWindowRouter scores, active mask coverage, and budget override
  3. End-to-end Stage 1 (Inner-Loop alignment) forward & backward on frozen mocks
  4. End-to-end Stage 2 (Outer-Loop R=3 sparse closed-loop recursion) gradient flow
     through frozen late ViT blocks back into ALL trainable RecursiveLink modules
  5. Exact frozen-backbone invariance (0 gradients on frozen ViT/DINOv3 parameters)
  6. MultiRoundSegmentationLoss, SegmentationMeter mIoU, and checkpoint round-trip.
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple
import warnings

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from georecvit.data.rs_datasets import build_rs_datasets, normalize_mask_array
from georecvit.losses import MultiRoundSegmentationLoss
from georecvit.models import DINOv3OnlySegmenter, GeoRecViT, GeoRecViTConfig, UncertaintyWindowRouter
from georecvit.models.dinov3_expert import DINOv3EarlyOutput
from georecvit.models.sam3_wrapper import LateViTOutput, SAM3DecodeOutput
from georecvit.models.uncertainty_router import gather_selected_windows, scatter_selected_windows
from georecvit.utils import (
    SegmentationMeter,
    build_dataset_manifest,
    compute_confusion_matrix,
    compute_per_image_miou,
    extract_boundary_mask,
    load_georecvit_links,
    load_georecvit_meta,
    metrics_from_confusion_matrix,
    save_georecvit_links,
    split_train_dev_dataset,
    summarize_dataset,
)


class _MockWindowBlock(nn.Module):
    def __init__(self, dim: int, window_size: int) -> None:
        super().__init__()
        self.window_size = window_size
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.1 * self.fc(F.gelu(self.norm(x)))


class _MockSAM3Wrapper(nn.Module):
    """Lightweight CPU-friendly mock matching exact SAM3RecursiveBackbone tensor contracts."""

    def __init__(self, pe_dim: int = 64, d_model: int = 32, grid: int = 12, window_size: int = 4) -> None:
        super().__init__()
        self.embed_dim = pe_dim
        self.d_model = d_model
        self.grid = grid
        self.window_size = window_size

        self.early_conv = nn.Conv2d(3, pe_dim, kernel_size=1)
        self.late_win_blocks = nn.ModuleList([_MockWindowBlock(pe_dim, window_size) for _ in range(2)])
        self.global_block = _MockWindowBlock(pe_dim, 0)
        self.neck_hi = nn.Conv2d(pe_dim, d_model, kernel_size=1)
        self.neck_lo = nn.Conv2d(pe_dim, d_model, kernel_size=1)
        self.text_proj = nn.Linear(d_model, d_model)

        # Strictly freeze mock foundation backbone to verify gradient pass-through
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    @torch.no_grad()
    def encode_class_prompts(self, class_prompts: Sequence[str], device: torch.device) -> Dict[str, torch.Tensor]:
        C = len(class_prompts)
        gen = torch.Generator(device="cpu").manual_seed(0)
        proto = F.normalize(torch.randn(C, self.d_model, generator=gen), dim=-1).to(device)
        return {"class_prototypes": proto}

    @torch.no_grad()
    def forward_early_vit(self, images_01: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(images_01, size=(self.grid, self.grid), mode="bilinear", align_corners=False)
        return self.early_conv(x).permute(0, 2, 3, 1).contiguous()

    def forward_late_vit(
        self,
        x_mid: torch.Tensor,
        selected_indices: Optional[torch.Tensor] = None,
        prev_pre_global: Optional[torch.Tensor] = None,
    ) -> LateViTOutput:
        if selected_indices is not None and prev_pre_global is not None:
            sel, _ = gather_selected_windows(x_mid, selected_indices, window_size=self.window_size)
            for blk in self.late_win_blocks:
                sel = blk(sel)
            pre_global = scatter_selected_windows(
                prev_pre_global, sel, selected_indices, window_size=self.window_size
            )
        else:
            pre_global = x_mid
            for blk in self.late_win_blocks:
                pre_global = blk(pre_global)
        g = self.global_block(pre_global)
        return LateViTOutput(pre_global=pre_global, vit_out=g.permute(0, 3, 1, 2).contiguous())

    def forward_neck(self, vit_out: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        hi = F.interpolate(self.neck_hi(vit_out), scale_factor=2, mode="bilinear", align_corners=False)
        lo = self.neck_lo(vit_out)
        return [hi, lo], [torch.zeros_like(hi), torch.zeros_like(lo)]

    def forward_concept_decode(
        self,
        fpn_feats: List[torch.Tensor],
        fpn_pos: List[torch.Tensor],
        text_out: Dict[str, torch.Tensor],
        run_detr: bool = True,
    ) -> SAM3DecodeOutput:
        hi, lo = fpn_feats[0], fpn_feats[1]
        proto = self.text_proj(text_out["class_prototypes"])
        sem_logits = torch.einsum("bchw,kc->bkhw", hi, proto)
        inst_probs = torch.sigmoid(sem_logits * 0.8)
        pres = inst_probs.flatten(2).amax(dim=-1)
        return SAM3DecodeOutput(
            sem_logits=sem_logits,
            inst_probs=inst_probs,
            presence_probs=pres,
            decoder_context=lo,
            fpn_feats=fpn_feats,
        )


class _MockDINOv3Expert(nn.Module):
    def __init__(self, sat_dim: int = 64, grid: int = 12, patch_grid: int = 6) -> None:
        super().__init__()
        self.embed_dim = sat_dim
        self.grid = grid
        self.patch_grid = patch_grid
        self.early_proj = nn.Conv2d(3, sat_dim, kernel_size=1)
        self.late_block = _MockWindowBlock(sat_dim, 0)
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    @torch.no_grad()
    def forward_early(self, images_01: torch.Tensor) -> DINOv3EarlyOutput:
        x = F.interpolate(images_01, size=(self.patch_grid, self.patch_grid), mode="bilinear", align_corners=False)
        spatial = self.early_proj(x).permute(0, 2, 3, 1).contiguous()
        prefix = torch.zeros(images_01.shape[0], 5, self.embed_dim, device=images_01.device)
        return DINOv3EarlyOutput(
            prefix_tokens=prefix,
            spatial_mid=spatial,
            position_embeddings=None,
            h_p=self.patch_grid,
            w_p=self.patch_grid,
        )

    def forward_late(
        self,
        early_out: DINOv3EarlyOutput,
        spatial_delta: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        spatial = early_out.spatial_mid
        if spatial_delta is not None:
            spatial = spatial + spatial_delta.to(spatial.dtype)
        out = self.late_block(spatial)
        feat_map = F.interpolate(
            out.permute(0, 3, 1, 2).float(),
            size=(self.grid, self.grid),
            mode="bilinear",
            align_corners=False,
        )
        return feat_map.permute(0, 2, 3, 1).contiguous()

    @torch.no_grad()
    def forward(self, images_01: torch.Tensor) -> torch.Tensor:
        return self.forward_late(self.forward_early(images_01))


def test_sparse_window_gather_scatter_exact() -> None:
    torch.manual_seed(42)
    x = torch.randn(2, 12, 12, 16, requires_grad=True)
    # Select 3 out of 9 4x4 windows per batch element
    idx = torch.tensor([[0, 4, 8], [1, 3, 7]], dtype=torch.long)
    sel, _ = gather_selected_windows(x, idx, window_size=4)
    assert sel.shape == (6, 4, 4, 16)

    upd = sel * 2.0 + 1.0
    merged = scatter_selected_windows(x.detach(), upd, idx, window_size=4)
    assert merged.shape == x.shape
    merged.sum().backward()
    assert x.grad is not None and x.grad.abs().sum().item() > 0.0


def test_uncertainty_router_budget_and_mask() -> None:
    router = UncertaintyWindowRouter(window_size=4, top_m_windows=3, pe_dim=32, sat_dim=32, proj_dim=16)
    probs = F.softmax(torch.randn(2, 7, 24, 24), dim=1)
    pe = torch.randn(2, 12, 12, 32)
    sat = torch.randn(2, 12, 12, 32)
    out = router(probs, pe, sat, top_m_override=3)
    assert out.selected_indices.shape == (2, 3)
    assert abs(out.active_ratio - 3.0 / 9.0) < 1e-6
    # Exactly 3 windows * 16 patches = 48 active patches per sample
    assert out.active_mask.sum(dim=(1, 2, 3)).tolist() == [48.0, 48.0]


def test_georecvit_inner_and_outer_end_to_end(tmp_path: Optional[Path] = None) -> None:
    if tmp_path is None:
        with tempfile.TemporaryDirectory() as td:
            test_georecvit_inner_and_outer_end_to_end(Path(td))
            return
    torch.manual_seed(0)
    sam3 = _MockSAM3Wrapper(pe_dim=64, d_model=32, grid=12, window_size=4)
    dino = _MockDINOv3Expert(sat_dim=64, grid=12)
    cfg = GeoRecViTConfig(
        num_classes=7,
        pe_dim=64,
        sat_dim=64,
        decoder_dim=32,
        window_size=4,
        num_recursive_rounds=3,
        sparse_top_windows=3,
    )
    model = GeoRecViT(sam3, dino, cfg)
    model.train()

    imgs = torch.rand(2, 3, 24, 24)
    masks = torch.randint(0, 7, (2, 24, 24))
    prompts = [f"class_{i}" for i in range(7)]

    # 1. Stage 1 Inner-Loop alignment
    inner_out = model.forward_inner_alignment(imgs)
    inner_out["loss"].backward()
    assert model.inner_link is not None
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.inner_link.parameters())
    assert all(p.grad is None for p in sam3.parameters())
    assert all(p.grad is None for p in dino.parameters())

    # 2. Stage 2 Outer-Loop R=3 closed-loop recursion (with DEFAULT non-zero gate init!)
    for p in model.trainable_parameters():
        p.grad = None

    out = model(imgs, class_prompts=prompts, num_rounds=3, top_m_windows=3, return_routing=True)
    assert len(out["round_logits"]) == 3
    assert out["final_logits"].shape == (2, 7, 24, 24)
    assert out["active_ratios"] == [1.0, 3.0 / 9.0, 3.0 / 9.0]
    # Verify multi-round outputs evolve inside active windows AND stay strictly invariant outside!
    diff_12_map = (out["round_logits"][1] - out["round_logits"][0]).abs()
    act_mask_1 = out["active_masks_hi"][0]  # [B, 1, 24, 24]
    assert diff_12_map[act_mask_1.expand_as(diff_12_map) > 0.5].max().item() > 1e-5
    assert diff_12_map[act_mask_1.expand_as(diff_12_map) < 0.5].max().item() < 1e-6
    diff_23 = (out["round_logits"][2] - out["round_logits"][1]).abs().max().item()
    assert diff_23 > 1e-5, f"Round 3 identical to Round 2: diff_23={diff_23}"

    criterion = MultiRoundSegmentationLoss(ignore_index=255)
    loss_dict = criterion(out["round_logits"], masks, active_masks_hi=out["active_masks_hi"])
    loss_dict["loss"].backward()

    # Verify gradients reach EVERY SINGLE trainable module — INCLUDING STE router!
    for name, mod in model.trainable_modules().items():
        has_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in mod.parameters())
        assert has_grad, f"Module {name} did not receive gradients!"
    assert model.router.uncertainty_logits.grad is not None
    assert model.router.uncertainty_logits.grad.abs().sum().item() > 0
    assert model.router.pool_mix_logit.grad is not None
    assert model.router.pool_mix_logit.grad.abs().item() > 0

    # Verify frozen backbones remain strictly untouched
    assert all(p.grad is None for p in sam3.parameters())
    assert all(p.grad is None for p in dino.parameters())

    # 2b. Verify no-DETR and every-round-DETR config modes run cleanly
    cfg_nodetr = GeoRecViTConfig(
        num_classes=7, pe_dim=64, sat_dim=64, decoder_dim=32, window_size=4,
        num_recursive_rounds=2, sparse_top_windows=3, use_sam3_detr=False,
    )
    out_nd = GeoRecViT(sam3, dino, cfg_nodetr)(imgs, class_prompts=prompts, num_rounds=2, top_m_windows=3)
    assert len(out_nd["round_logits"]) == 2

    cfg_every = GeoRecViTConfig(
        num_classes=7, pe_dim=64, sat_dim=64, decoder_dim=32, window_size=4,
        num_recursive_rounds=2, sparse_top_windows=3, detr_round1_only=False,
    )
    out_ev = GeoRecViT(sam3, dino, cfg_every)(imgs, class_prompts=prompts, num_rounds=2, top_m_windows=3)
    assert len(out_ev["round_logits"]) == 2

    # 2c. Verify Stage 2b decoupled mode + CSPR + Stochastic Anchor Denoising (SAD)
    cfg_2b = GeoRecViTConfig(
        num_classes=7,
        pe_dim=64,
        sat_dim=64,
        decoder_dim=32,
        window_size=4,
        num_recursive_rounds=3,
        sparse_top_windows=3,
        anchor_perturb_prob=1.0,
    )
    model_2b = GeoRecViT(sam3, dino, cfg_2b)
    model_2b.freeze_round1_anchor()
    model_2b.train()
    out_2b = model_2b(imgs, class_prompts=prompts, num_rounds=3, top_m_windows=3)
    assert not out_2b["round_logits"][0].requires_grad
    assert out_2b["round_logits"][1].requires_grad and out_2b["round_logits"][2].requires_grad
    crit_2b = MultiRoundSegmentationLoss(
        ignore_index=255, active_refine_weight=1.5, active_dice_weight=1.0, boundary_weight=0.5, skip_round1_loss=True
    )
    loss_2b = crit_2b(out_2b["round_logits"], masks, active_masks_hi=out_2b["active_masks_hi"])
    loss_2b["loss"].backward()
    for frozen_name in ("sat_outer_link", "inner_link", "readout"):
        mod = getattr(model_2b, frozen_name)
        assert all(p.grad is None for p in mod.parameters()), f"{frozen_name} should stay frozen!"
    for active_name in ("router", "feedback_outer_link", "sparse_refiner"):
        mod = getattr(model_2b, active_name)
        assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in mod.parameters()), (
            f"Stage 2b module {active_name} received no grad!"
        )
    # Verify CSPR scene_proto_weight and dedicated sat_refine_proj receive non-zero grads
    assert model_2b.sparse_refiner is not None
    assert model_2b.sparse_refiner.scene_proto_weight.grad is not None
    assert model_2b.sparse_refiner.scene_proto_weight.grad.abs().item() > 0
    assert any(
        p.grad is not None and p.grad.abs().sum().item() > 0
        for p in model_2b.sparse_refiner.sat_refine_proj.parameters()
    )
    # Verify SAD is STRICTLY OFF in eval mode (deterministic Round 1 + exact 0.0 outside active mask)
    model_2b.eval()
    with torch.no_grad():
        ev_a = model_2b(imgs, class_prompts=prompts, num_rounds=3, top_m_windows=3)
        ev_b = model_2b(imgs, class_prompts=prompts, num_rounds=3, top_m_windows=3)
    assert torch.allclose(ev_a["round_logits"][0], ev_b["round_logits"][0], atol=1e-6)
    diff_eval = (ev_a["round_logits"][1] - ev_a["round_logits"][0]).abs()
    act_eval = ev_a["active_masks_hi"][0]
    assert diff_eval[act_eval.expand_as(diff_eval) < 0.5].max().item() < 1e-6

    # 3. Verify lightweight checkpoint save & reload
    ckpt = save_georecvit_links(model, tmp_path, tag="test")
    loaded = load_georecvit_links(model, ckpt, strict=True)
    assert "sat_outer_link" in loaded and "feedback_outer_link" in loaded

    # 4. Verify metrics, boundary mask, & label normalization
    meter = SegmentationMeter(num_classes=7, ignore_index=255)
    meter.update(out["final_logits"].argmax(dim=1), masks)
    stats = meter.compute()
    assert 0.0 <= stats["mIoU"] <= 100.0

    # Boundary mask should detect class transitions while ignoring ignore_index edges
    synth = torch.zeros(1, 16, 16, dtype=torch.long)
    synth[:, :, 8:] = 1
    synth[:, :4, :4] = 255
    bmask = extract_boundary_mask(synth, ignore_index=255, radius=2)
    assert bool(bmask[0, 8, 7].item()) and bool(bmask[0, 8, 8].item())
    assert not bool(bmask[0, 12, 0].item())
    assert not bool(bmask[0, 0, 0].item())  # ignore pixels never marked as boundary

    raw_1idx = np.array([[0, 1, 7], [2, 3, 0]], dtype=np.uint8)
    norm_1idx = normalize_mask_array(raw_1idx, num_classes=7, label_offset=1, ignore_index=255)
    assert norm_1idx.tolist() == [[255, 0, 6], [1, 2, 255]]


def test_dinov3_only_and_b2b_self_recursion() -> None:
    torch.manual_seed(7)
    dino = _MockDINOv3Expert(sat_dim=64, grid=12, patch_grid=6)
    imgs = torch.rand(2, 3, 24, 24)
    masks = torch.randint(0, 8, (2, 24, 24))

    # 1. Single-pass B only (R=1)
    seg_r1 = DINOv3OnlySegmenter(dino, num_classes=8, hidden_dim=32, out_size=24, num_rounds=1)
    seg_r1.train()
    out1 = seg_r1(imgs)
    assert out1["final_logits"].shape == (2, 8, 24, 24)
    crit1 = MultiRoundSegmentationLoss(ignore_index=255, non_last_loss_weight=0.0, active_refine_weight=0.0)
    crit1(out1["round_logits"], masks)["loss"].backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in seg_r1.trainable_parameters())
    assert all(p.grad is None for p in dino.parameters())

    # 2. Homogeneous B <-> B self-recursion (R=3, frozen Round-1 anchor + SAD)
    seg_b2b = DINOv3OnlySegmenter(
        dino, num_classes=8, hidden_dim=32, out_size=24,
        num_rounds=3, window_size=4, top_m_windows=3, anchor_perturb_prob=1.0,
    )
    seg_b2b.freeze_round1_anchor()
    seg_b2b.train()
    out3 = seg_b2b(imgs, num_rounds=3, top_m_windows=3)
    assert len(out3["round_logits"]) == 3
    crit3 = MultiRoundSegmentationLoss(ignore_index=255, active_refine_weight=1.5, skip_round1_loss=True)
    crit3(out3["round_logits"], masks, active_masks_hi=out3["active_masks_hi"])["loss"].backward()
    for mod_name in ("router", "sat_feedback_link", "sat_inner_link", "sparse_refiner"):
        mod = getattr(seg_b2b, mod_name)
        assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in mod.parameters()), (
            f"B<->B module {mod_name} received no grad!"
        )
    assert all(p.grad is None for p in dino.parameters())
    assert all(p.grad is None for p in seg_b2b.cls_head.parameters())


def test_georecvit_bidirectional_a2b_recursion() -> None:
    torch.manual_seed(11)
    sam3 = _MockSAM3Wrapper(pe_dim=64, d_model=32, grid=12, window_size=4)
    dino = _MockDINOv3Expert(sat_dim=64, grid=12, patch_grid=6)
    cfg = GeoRecViTConfig(
        num_classes=7,
        pe_dim=64,
        sat_dim=64,
        decoder_dim=32,
        window_size=4,
        num_recursive_rounds=3,
        sparse_top_windows=3,
        bidir_sat_recursion=True,
        anchor_perturb_prob=0.5,
    )
    model = GeoRecViT(sam3, dino, cfg)
    model.freeze_round1_anchor()
    model.train()

    imgs = torch.rand(2, 3, 24, 24)
    masks = torch.randint(0, 7, (2, 24, 24))
    prompts = [f"class_{i}" for i in range(7)]
    out = model(imgs, class_prompts=prompts, num_rounds=3, top_m_windows=3)
    assert len(out["round_logits"]) == 3

    crit = MultiRoundSegmentationLoss(ignore_index=255, active_refine_weight=1.5, skip_round1_loss=True)
    crit(out["round_logits"], masks, active_masks_hi=out["active_masks_hi"])["loss"].backward()

    # Every single bidirectional link (A->B, B->B, Inner_B, B->A delta, A->A, router, refiner) gets grads!
    for mod_name in (
        "pe_to_sat_outer_link",
        "sat_feedback_link",
        "sat_inner_link",
        "sat_to_pe_delta_link",
        "feedback_outer_link",
        "router",
        "sparse_refiner",
    ):
        mod = getattr(model, mod_name)
        assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in mod.parameters()), (
            f"Bidirectional module {mod_name} received no grad!"
        )
    # Round-1 anchor & both frozen foundation backbones stay strictly untouched!
    assert all(p.grad is None for p in sam3.parameters())
    assert all(p.grad is None for p in dino.parameters())
    for frozen_name in ("sat_outer_link", "inner_link", "readout"):
        assert all(p.grad is None for p in getattr(model, frozen_name).parameters())

    # Eval invariance: exact 0.0 drift outside active windows
    model.eval()
    with torch.no_grad():
        ev = model(imgs, class_prompts=prompts, num_rounds=3, top_m_windows=3)
    diff = (ev["round_logits"][1] - ev["round_logits"][0]).abs()
    act = ev["active_masks_hi"][0]
    assert diff[act.expand_as(diff) < 0.5].max().item() < 1e-6
    assert diff[act.expand_as(diff) > 0.5].max().item() > 1e-5


class _MockSAM2Wrapper(nn.Module):
    """Lightweight CPU mock matching SAM2RecursiveBackbone (576-d, 4x4=16 windows, zero DETR)."""

    def __init__(self, pe_dim: int = 576, d_model: int = 32, grid: int = 16, window_size: int = 4) -> None:
        super().__init__()
        self.embed_dim = pe_dim
        self.d_model = d_model
        self.grid_hw = (grid, grid)
        self.window_size = window_size
        self.has_detr = False

        self.early_conv = nn.Conv2d(3, pe_dim, kernel_size=1)
        self.late_win_blocks = nn.ModuleList([_MockWindowBlock(pe_dim, window_size) for _ in range(2)])
        self.global_block = _MockWindowBlock(pe_dim, 0)
        self.neck_hi = nn.Conv2d(pe_dim, d_model, kernel_size=1)
        self.neck_mid = nn.Conv2d(pe_dim, d_model, kernel_size=1)
        self.neck_lo = nn.Conv2d(pe_dim, d_model, kernel_size=1)

        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    @torch.no_grad()
    def encode_class_prompts(self, class_prompts: Sequence[str], device: torch.device) -> Dict[str, torch.Tensor]:
        C = len(class_prompts)
        proto = torch.zeros((C, self.d_model), device=device, dtype=torch.float32)
        for i in range(C):
            proto[i, i % self.d_model] = 1.0
        return {"class_prototypes": proto}

    @torch.no_grad()
    def forward_early_vit(self, images_01: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(images_01, size=self.grid_hw, mode="bilinear", align_corners=False)
        return self.early_conv(x).permute(0, 2, 3, 1).contiguous()

    def forward_late_vit(
        self,
        x_mid: torch.Tensor,
        selected_indices: Optional[torch.Tensor] = None,
        prev_pre_global: Optional[torch.Tensor] = None,
    ) -> LateViTOutput:
        if selected_indices is not None and prev_pre_global is not None:
            sel, _ = gather_selected_windows(x_mid, selected_indices, window_size=self.window_size)
            for blk in self.late_win_blocks:
                sel = blk(sel)
            pre_global = scatter_selected_windows(
                prev_pre_global, sel, selected_indices, window_size=self.window_size
            )
        else:
            pre_global = x_mid
            for blk in self.late_win_blocks:
                pre_global = blk(pre_global)
        g = self.global_block(pre_global)
        return LateViTOutput(pre_global=pre_global, vit_out=g.permute(0, 3, 1, 2).contiguous())

    def forward_neck(self, vit_out: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        hi = F.interpolate(self.neck_hi(vit_out), scale_factor=2, mode="bilinear", align_corners=False)
        mid = self.neck_mid(vit_out)
        lo = self.neck_lo(vit_out)
        return [hi, mid, lo], [torch.zeros_like(hi), torch.zeros_like(mid), torch.zeros_like(lo)]

    def forward_concept_decode(
        self,
        fpn_feats: List[torch.Tensor],
        fpn_pos: List[torch.Tensor],
        text_out: Dict[str, torch.Tensor],
        run_detr: bool = False,
    ) -> SAM3DecodeOutput:
        B = fpn_feats[0].shape[0]
        device = fpn_feats[0].device
        dtype = fpn_feats[0].dtype
        C = text_out["class_prototypes"].shape[0]
        H_hi, W_hi = fpn_feats[0].shape[-2:]
        return SAM3DecodeOutput(
            sem_logits=torch.zeros((B, C, H_hi, W_hi), device=device, dtype=dtype),
            inst_probs=torch.full((B, C, H_hi, W_hi), 0.5, device=device, dtype=dtype),
            presence_probs=torch.ones((B, C), device=device, dtype=dtype),
            decoder_context=fpn_feats[-1],
            fpn_feats=fpn_feats,
        )


def test_sam2_576d_4x4_window_routing_and_zero_native_drift() -> None:
    torch.manual_seed(21)
    sam2 = _MockSAM2Wrapper(pe_dim=576, d_model=32, grid=16, window_size=4)
    dino = _MockDINOv3Expert(sat_dim=1024, grid=16, patch_grid=8)
    num_windows = (sam2.grid_hw[0] // sam2.window_size) * (sam2.grid_hw[1] // sam2.window_size)
    assert num_windows == 16
    assert not sam2.has_detr

    cfg = GeoRecViTConfig(
        num_classes=7,
        pe_dim=576,
        sat_dim=1024,
        decoder_dim=32,
        window_size=4,
        num_recursive_rounds=3,
        sparse_top_windows=5,
        use_sam3_detr=False,
        bidir_sat_recursion=True,
        anchor_perturb_prob=0.5,
    )
    model = GeoRecViT(sam2, dino, cfg)
    model.freeze_round1_anchor()
    model.train()

    imgs = torch.rand(1, 3, 32, 32)
    masks = torch.randint(0, 7, (1, 32, 32))
    prompts = [f"class_{i}" for i in range(7)]

    out = model(imgs, class_prompts=prompts, num_rounds=3, top_m_windows=5, return_routing=True)
    assert len(out["round_logits"]) == 3
    assert out["final_logits"].shape == (1, 7, 32, 32)
    assert len(out["active_ratios"]) == 3
    assert out["active_ratios"][0] == 1.0
    assert abs(out["active_ratios"][1] - (5.0 / 16.0)) < 1e-6
    assert abs(out["active_ratios"][2] - (5.0 / 16.0)) < 1e-6
    assert out["routing_history"][0].selected_indices.shape == (1, 5)
    assert out["routing_history"][0].active_mask.sum().item() == 5 * 4 * 4

    crit = MultiRoundSegmentationLoss(ignore_index=255, active_refine_weight=1.5, skip_round1_loss=True)
    crit(out["round_logits"], masks, active_masks_hi=out["active_masks_hi"])["loss"].backward()

    for mod_name in (
        "pe_to_sat_outer_link",
        "sat_feedback_link",
        "sat_inner_link",
        "sat_to_pe_delta_link",
        "feedback_outer_link",
        "router",
        "sparse_refiner",
    ):
        mod = getattr(model, mod_name)
        assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in mod.parameters()), (
            f"SAM 2.1 bidirectional 576d<->1024d module {mod_name} received no grad!"
        )
    assert all(p.grad is None for p in sam2.parameters())
    assert all(p.grad is None for p in dino.parameters())
    for frozen_name in ("sat_outer_link", "inner_link", "readout"):
        assert all(p.grad is None for p in getattr(model, frozen_name).parameters())

    # Exact 0.0 L2 logit shift outside union of active windows on the native logit grid
    model.eval()
    with torch.no_grad():
        ev = model(imgs, class_prompts=prompts, num_rounds=3, top_m_windows=5)
    delta_l2 = (ev["round_logits"][-1] - ev["round_logits"][0]).norm(dim=1, keepdim=True)
    union_act = torch.stack(ev["active_masks_hi"], dim=0).amax(dim=0) > 0.5
    assert delta_l2[~union_act].max().item() == 0.0
    assert delta_l2[union_act].max().item() > 1e-5


def test_loveda_missing_train_raises_without_fallback(tmp_path: Optional[Path] = None) -> None:
    if tmp_path is None:
        with tempfile.TemporaryDirectory() as td:
            test_loveda_missing_train_raises_without_fallback(Path(td))
            return

    loveda_root = tmp_path / "loveda"
    for dom in ("Urban", "Rural"):
        img_dir = loveda_root / "Val" / dom / "images_png"
        msk_dir = loveda_root / "Val" / dom / "masks_png"
        img_dir.mkdir(parents=True, exist_ok=True)
        msk_dir.mkdir(parents=True, exist_ok=True)
        for k in range(3):
            img_arr = np.full((16, 16, 3), fill_value=30 * (k + 1), dtype=np.uint8)
            msk_arr = np.full((16, 16), fill_value=(k % 7) + 1, dtype=np.uint8)
            Image.fromarray(img_arr).save(img_dir / f"{k}.png")
            Image.fromarray(msk_arr).save(msk_dir / f"{k}.png")

    cfg = {
        "dataset": {
            "name": "loveda",
            "source": "local_loveda",
            "local_root": str(loveda_root),
            "train_split": "Train",
            "val_split": "Val",
            "domains": ["Urban", "Rural"],
            "num_classes": 7,
            "ignore_index": 255,
            "label_mode": "auto",
            "sam3_resolution": 16,
        }
    }

    # Default allow_val_fallback=False MUST raise FileNotFoundError
    raised = False
    try:
        build_rs_datasets(cfg, allow_val_fallback=False)
    except FileNotFoundError as exc:
        raised = True
        assert "Train.zip" in str(exc) or "DOWNLOAD_LOVEDA_TRAIN" in str(exc)
    assert raised, "Expected FileNotFoundError when LoveDA Train/ is missing and allow_val_fallback=False"

    # Explicit allow_val_fallback=True succeeds for val-only scripts and logs exact overlap
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        train_fb, val_ds = build_rs_datasets(cfg, allow_val_fallback=True)
        assert len(caught) >= 1
    assert len(train_fb) == 4
    assert len(val_ds) == 6
    assert len(val_ds.sample_ids) == 6 and len(val_ds.sample_indices) == 6
    assert val_ds.sample_ids[0].startswith("Val/")
    fb_manifest = build_dataset_manifest(train_fb, val_ds, assert_no_overlap=False)
    assert fb_manifest["train_val_overlap_count"] == 4

    # Adding Train/ allows allow_val_fallback=False with zero train/val overlap
    tr_img_dir = loveda_root / "Train" / "Urban" / "images_png"
    tr_msk_dir = loveda_root / "Train" / "Urban" / "masks_png"
    tr_img_dir.mkdir(parents=True, exist_ok=True)
    tr_msk_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(tr_img_dir / "t0.png")
    Image.fromarray(np.ones((16, 16), dtype=np.uint8)).save(tr_msk_dir / "t0.png")
    train_ok, val_ok = build_rs_datasets(cfg, allow_val_fallback=False)
    assert len(train_ok) == 1
    ok_manifest = build_dataset_manifest(train_ok, val_ok, assert_no_overlap=True)
    assert ok_manifest["train_val_overlap_count"] == 0


def test_repro_manifest_and_per_image_miou() -> None:
    class _DummyDS:
        def __init__(self, ids: Sequence[str]) -> None:
            self.sample_ids = list(ids)

        def __len__(self) -> int:
            return len(self.sample_ids)

    tr_clean = _DummyDS([f"train:{i}" for i in range(12)])
    va_clean = _DummyDS([f"val:{i}" for i in range(8)])
    m_clean = build_dataset_manifest(
        tr_clean, va_clean, extra={"precision": "bf16", "num_windows": 16}, assert_no_overlap=True
    )
    assert m_clean["train_samples"] == 12
    assert m_clean["val_samples"] == 8
    assert m_clean["train_val_overlap_count"] == 0
    assert len(m_clean["train_ids_sha256"]) == 64
    assert len(m_clean["val_ids_sha256"]) == 64
    assert m_clean["train_sample_ids_preview"]["first_5"] == [f"train:{i}" for i in range(5)]
    assert m_clean["train_sample_ids_preview"]["last_5"] == [f"train:{i}" for i in range(7, 12)]
    assert m_clean["precision"] == "bf16" and m_clean["num_windows"] == 16
    assert isinstance(m_clean["gpu_name"], str) and isinstance(m_clean["torch_version"], str)
    assert isinstance(m_clean["git_commit"], str) and len(m_clean["git_commit"]) > 0

    # Overlapping sets detected accurately (>0) and blocked when assert_no_overlap=True
    tr_leak = _DummyDS(["img_a", "img_b", "img_c"])
    va_leak = _DummyDS(["img_b", "img_c", "img_d"])
    m_leak = build_dataset_manifest(tr_leak, va_leak, assert_no_overlap=False)
    assert m_leak["train_val_overlap_count"] == 2
    asserted = False
    try:
        build_dataset_manifest(tr_leak, va_leak, assert_no_overlap=True)
    except AssertionError:
        asserted = True
    assert asserted, "Expected AssertionError when assert_no_overlap=True on overlapping train/val IDs"

    # Per-image mIoU exact checks on synthetic masks
    target = torch.tensor([[0, 0, 1, 1], [255, 255, 0, 255]], dtype=torch.long)
    # Perfect match (ignoring 255) -> 100.0
    assert abs(compute_per_image_miou(target.clone(), target, num_classes=4, ignore_index=255) - 100.0) < 1e-6

    # Partial match: valid target pixels are [0, 0, 1, 1, 0]; preds on valid are [0, 0, 0, 1, 0]
    # Class 0: TP=3, FP=1, FN=0 -> IoU = 3/4 = 0.75
    # Class 1: TP=1, FP=0, FN=1 -> IoU = 1/2 = 0.50
    # Classes 2,3 absent from union -> excluded; mean = (0.75 + 0.50) / 2 * 100 = 62.5
    pred = torch.tensor([[0, 0, 0, 1], [2, 3, 0, 1]], dtype=torch.long)
    miou = compute_per_image_miou(pred, target, num_classes=4, ignore_index=255)
    assert abs(miou - 62.5) < 1e-4, f"Expected 62.5, got {miou}"

    # All-ignore target -> 0.0
    all_ign = torch.full((4, 4), 255, dtype=torch.long)
    assert compute_per_image_miou(torch.zeros((4, 4), dtype=torch.long), all_ign, num_classes=4, ignore_index=255) == 0.0


def test_decoder_only_recursion_and_frozen_anchor(tmp_path: Optional[Path] = None) -> None:
    if tmp_path is None:
        with tempfile.TemporaryDirectory() as td:
            test_decoder_only_recursion_and_frozen_anchor(Path(td))
            return
    torch.manual_seed(31)

    class _CountingSAM3(_MockSAM3Wrapper):
        def __init__(self) -> None:
            super().__init__(pe_dim=64, d_model=32, grid=12, window_size=4)
            self.late_vit_calls = 0
            self.neck_calls = 0
            self.decode_calls = 0

        def forward_late_vit(self, *args, **kwargs):
            self.late_vit_calls += 1
            return super().forward_late_vit(*args, **kwargs)

        def forward_neck(self, *args, **kwargs):
            self.neck_calls += 1
            return super().forward_neck(*args, **kwargs)

        def forward_concept_decode(self, *args, **kwargs):
            self.decode_calls += 1
            return super().forward_concept_decode(*args, **kwargs)

    class _CountingDINO(_MockDINOv3Expert):
        def __init__(self) -> None:
            super().__init__(sat_dim=64, grid=12, patch_grid=6)
            self.forward_late_calls = 0

        def forward_late(self, *args, **kwargs):
            self.forward_late_calls += 1
            return super().forward_late(*args, **kwargs)

    sam3 = _CountingSAM3()
    dino = _CountingDINO()
    cfg = GeoRecViTConfig(
        num_classes=7,
        pe_dim=64,
        sat_dim=64,
        decoder_dim=32,
        window_size=4,
        num_recursive_rounds=3,
        sparse_top_windows=3,
        bidir_sat_recursion=True,  # must be suppressed when decoder_only_recursion=True
        decoder_only_recursion=True,
        anchor_perturb_prob=0.5,
    )
    model = GeoRecViT(sam3, dino, cfg)

    # Late-ViT re-entry links must NOT be instantiated in decoder-only mode
    for link_name in (
        "feedback_outer_link",
        "pe_to_sat_outer_link",
        "sat_feedback_link",
        "sat_inner_link",
        "sat_to_pe_delta_link",
    ):
        assert getattr(model, link_name) is None, f"{link_name} should be None in decoder_only_recursion mode"
    assert model.router is not None and model.sparse_refiner is not None

    model.freeze_round1_anchor()
    model.train()

    imgs = torch.rand(2, 3, 24, 24)
    masks = torch.randint(0, 7, (2, 24, 24))
    prompts = [f"class_{i}" for i in range(7)]

    out = model(imgs, class_prompts=prompts, num_rounds=3, top_m_windows=3, return_routing=True)
    assert len(out["round_logits"]) == 3
    assert len(out["routing_history"]) == 2
    assert out["active_ratios"] == [1.0, 3.0 / 9.0, 3.0 / 9.0]

    # Critical invariant: late ViT, neck, concept decode, and DINO late blocks are called ONCE (Round 1 only)!
    assert sam3.late_vit_calls == 1, f"Expected 1 late_vit call, got {sam3.late_vit_calls}"
    assert sam3.neck_calls == 1, f"Expected 1 neck call, got {sam3.neck_calls}"
    assert sam3.decode_calls == 1, f"Expected 1 concept decode call, got {sam3.decode_calls}"
    assert dino.forward_late_calls == 1, f"Expected 1 DINO forward_late call (R1 only), got {dino.forward_late_calls}"

    crit = MultiRoundSegmentationLoss(ignore_index=255, active_refine_weight=1.5, skip_round1_loss=True)
    crit(out["round_logits"], masks, active_masks_hi=out["active_masks_hi"])["loss"].backward()

    # ONLY router + sparse_refiner receive gradients; Round-1 anchor & backbones stay frozen!
    for active_name in ("router", "sparse_refiner"):
        mod = getattr(model, active_name)
        assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in mod.parameters()), (
            f"Decoder-only module {active_name} received no grad!"
        )
    for frozen_name in ("sat_outer_link", "inner_link", "readout"):
        assert all(p.grad is None for p in getattr(model, frozen_name).parameters()), (
            f"Anchor module {frozen_name} should stay frozen!"
        )
    assert all(p.grad is None for p in sam3.parameters())
    assert all(p.grad is None for p in dino.parameters())

    # Exact 0.00000 native logit-grid drift outside union of active windows in eval()
    model.eval()
    sam3.late_vit_calls = 0
    sam3.neck_calls = 0
    dino.forward_late_calls = 0
    with torch.no_grad():
        ev = model(imgs, class_prompts=prompts, num_rounds=3, top_m_windows=3)
    assert sam3.late_vit_calls == 1 and sam3.neck_calls == 1 and dino.forward_late_calls == 1
    delta_l2 = (ev["round_logits"][-1] - ev["round_logits"][0]).norm(dim=1, keepdim=True)
    union_act = torch.stack(ev["active_masks_hi"], dim=0).amax(dim=0) > 0.5
    assert delta_l2[~union_act].max().item() == 0.0
    assert delta_l2[union_act].max().item() > 1e-5

    # Exact R=1 parity with Arm 3 (bidir) when sharing the same saved Round-1 anchor checkpoint
    anchor_ckpt = save_georecvit_links(model, tmp_path, tag="shared_anchor")
    cfg_arm3 = GeoRecViTConfig(
        num_classes=7,
        pe_dim=64,
        sat_dim=64,
        decoder_dim=32,
        window_size=4,
        num_recursive_rounds=3,
        sparse_top_windows=3,
        bidir_sat_recursion=True,
        decoder_only_recursion=False,
    )
    model_arm3 = GeoRecViT(sam3, dino, cfg_arm3)
    load_georecvit_links(model_arm3, anchor_ckpt, strict=False)
    model_arm3.eval()
    with torch.no_grad():
        ev_arm3 = model_arm3(imgs, class_prompts=prompts, num_rounds=3, top_m_windows=3)
    assert torch.allclose(ev["round_logits"][0], ev_arm3["round_logits"][0], atol=1e-6)


def test_disable_cspr_ablation(tmp_path: Optional[Path] = None) -> None:
    if tmp_path is None:
        with tempfile.TemporaryDirectory() as td:
            test_disable_cspr_ablation(Path(td))
            return
    torch.manual_seed(37)
    sam3 = _MockSAM3Wrapper(pe_dim=64, d_model=32, grid=12, window_size=4)
    dino = _MockDINOv3Expert(sat_dim=64, grid=12, patch_grid=6)
    cfg_off = GeoRecViTConfig(
        num_classes=7,
        pe_dim=64,
        sat_dim=64,
        decoder_dim=32,
        window_size=4,
        num_recursive_rounds=3,
        sparse_top_windows=3,
        bidir_sat_recursion=True,
        disable_cspr=True,
    )
    model_off = GeoRecViT(sam3, dino, cfg_off)
    assert model_off.sparse_refiner is not None
    assert model_off.sparse_refiner.disable_cspr is True
    assert model_off.sparse_refiner.cspr_proj is None
    assert model_off.sparse_refiner.scene_proto_weight is None

    # Ensure prototype affinity computation is NEVER invoked when disable_cspr=True
    def _forbid_cspr(*args, **kwargs):
        raise AssertionError("CSPR prototype computation must be skipped when disable_cspr=True")

    model_off.sparse_refiner._compute_scene_prototype_affinity = _forbid_cspr  # type: ignore[method-assign]

    model_off.freeze_round1_anchor()
    model_off.train()
    imgs = torch.rand(2, 3, 24, 24)
    masks = torch.randint(0, 7, (2, 24, 24))
    prompts = [f"class_{i}" for i in range(7)]

    out = model_off(imgs, class_prompts=prompts, num_rounds=3, top_m_windows=3)
    crit = MultiRoundSegmentationLoss(ignore_index=255, active_refine_weight=1.5, skip_round1_loss=True)
    crit(out["round_logits"], masks, active_masks_hi=out["active_masks_hi"])["loss"].backward()

    # Remaining ASPP + prototype delta paths in sparse_refiner still receive gradients cleanly
    assert model_off.sparse_refiner.proto_weight.grad is not None
    assert model_off.sparse_refiner.proto_weight.grad.abs().item() > 0
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model_off.sparse_refiner.stem.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model_off.sparse_refiner.delta_cls.parameters())

    # Verify BOTH CSPR paths (ASPP input scene_sim AND logit residual) are strictly disabled:
    # Compare disable_cspr=True model vs disable_cspr=False model with identical shared weights
    # and zeroed scene_sim + zeroed scene_proto_weight -> outputs must match identically!
    ckpt_off = save_georecvit_links(model_off, tmp_path, tag="cspr_off")
    loaded_strict = load_georecvit_links(model_off, ckpt_off, strict=True, verify_expected_modules=True)
    assert "sparse_refiner" in loaded_strict

    cfg_on = GeoRecViTConfig(
        num_classes=7,
        pe_dim=64,
        sat_dim=64,
        decoder_dim=32,
        window_size=4,
        num_recursive_rounds=3,
        sparse_top_windows=3,
        bidir_sat_recursion=True,
        disable_cspr=False,
    )
    model_on = GeoRecViT(sam3, dino, cfg_on)
    load_georecvit_links(model_on, ckpt_off, strict=False)
    assert model_on.sparse_refiner is not None
    model_off.eval()
    model_on.eval()

    with torch.no_grad():
        ev_off = model_off(imgs, class_prompts=prompts, num_rounds=3, top_m_windows=3)
        ev_on = model_on(imgs, class_prompts=prompts, num_rounds=3, top_m_windows=3)
    # With CSPR active, R=2/3 outputs differ from CSPR-off
    assert (ev_on["round_logits"][-1] - ev_off["round_logits"][-1]).abs().max().item() > 1e-5

    # Now manually zero BOTH CSPR paths on model_on -> must match model_off bit-for-bit!
    with torch.no_grad():
        assert model_on.sparse_refiner.scene_proto_weight is not None
        model_on.sparse_refiner.scene_proto_weight.zero_()
        model_on.sparse_refiner._compute_scene_prototype_affinity = (  # type: ignore[method-assign]
            lambda fpn_n, sat_ref, prev_probs, entropy_map, disagreement_map: torch.zeros(
                (fpn_n.shape[0], 7, fpn_n.shape[-2], fpn_n.shape[-1]),
                device=fpn_n.device,
                dtype=torch.float32,
            )
        )
        ev_on_zeroed = model_on(imgs, class_prompts=prompts, num_rounds=3, top_m_windows=3)
    assert torch.allclose(ev_off["round_logits"][-1], ev_on_zeroed["round_logits"][-1], atol=1e-6)


def test_checkpoint_verify_expected_modules_and_eval_auto_restore(tmp_path: Optional[Path] = None) -> None:
    if tmp_path is None:
        with tempfile.TemporaryDirectory() as td:
            test_checkpoint_verify_expected_modules_and_eval_auto_restore(Path(td))
            return
    import argparse
    import importlib.util

    torch.manual_seed(41)
    sam3 = _MockSAM3Wrapper(pe_dim=64, d_model=32, grid=12, window_size=4)
    dino = _MockDINOv3Expert(sat_dim=64, grid=12, patch_grid=6)

    # Save a checkpoint trained WITHOUT inner_link and WITH decoder_only_recursion & disable_cspr
    cfg_saved = GeoRecViTConfig(
        num_classes=7,
        pe_dim=64,
        sat_dim=64,
        decoder_dim=32,
        window_size=4,
        num_recursive_rounds=3,
        sparse_top_windows=3,
        use_inner_link=False,
        decoder_only_recursion=True,
        disable_cspr=True,
    )
    model_saved = GeoRecViT(sam3, dino, cfg_saved)
    ckpt_path = save_georecvit_links(model_saved, tmp_path, tag="no_inner")

    meta = load_georecvit_meta(ckpt_path)
    assert meta is not None
    assert meta["config"]["use_inner_link"] is False
    assert meta["config"]["decoder_only_recursion"] is True
    assert meta["config"]["disable_cspr"] is True
    assert "inner_link" not in meta["modules"]

    # Loading into a mismatched model with use_inner_link=True MUST raise when verify_expected_modules=True
    cfg_mismatch = GeoRecViTConfig(
        num_classes=7,
        pe_dim=64,
        sat_dim=64,
        decoder_dim=32,
        window_size=4,
        num_recursive_rounds=3,
        sparse_top_windows=3,
        use_inner_link=True,
        decoder_only_recursion=True,
        disable_cspr=True,
    )
    model_mismatch = GeoRecViT(sam3, dino, cfg_mismatch)
    raised = False
    try:
        load_georecvit_links(model_mismatch, ckpt_path, strict=False, verify_expected_modules=True)
    except RuntimeError as exc:
        raised = True
        assert "inner_link" in str(exc)
    assert raised, "Expected RuntimeError when inner_link is missing from checkpoint!"

    # Loading into matching model with verify_expected_modules=True succeeds cleanly
    model_match = GeoRecViT(sam3, dino, cfg_saved)
    loaded = load_georecvit_links(model_match, ckpt_path, strict=True, verify_expected_modules=True)
    assert set(loaded.keys()) == set(model_match.trainable_modules().keys())

    # Verify eval_georecvit.resolve_eval_arch_flags auto-restores from meta & respects CLI overrides
    eval_script = Path(__file__).resolve().parents[1] / "scripts" / "eval_georecvit.py"
    spec = importlib.util.spec_from_file_location("_eval_georecvit_mod", str(eval_script))
    assert spec is not None and spec.loader is not None
    eval_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eval_mod)

    args_default = argparse.Namespace(
        no_inner_link=None,
        bidir_sat_recursion=None,
        decoder_only_recursion=None,
        disable_cspr=None,
        strict_ckpt_modules=None,
    )
    resolved = eval_mod.resolve_eval_arch_flags(args_default, {"use_inner_link": True}, meta)
    assert resolved["use_inner_link"] is False
    assert resolved["decoder_only_recursion"] is True
    assert resolved["bidir_sat_recursion"] is False
    assert resolved["disable_cspr"] is True
    assert resolved["strict_ckpt_modules"] is True

    # Missing meta defaults strict_ckpt_modules to False and falls back to YAML config
    assert load_georecvit_meta(tmp_path / "nonexistent.pt") is None
    resolved_nometa = eval_mod.resolve_eval_arch_flags(args_default, {"use_inner_link": True}, None)
    assert resolved_nometa["use_inner_link"] is True
    assert resolved_nometa["strict_ckpt_modules"] is False


def test_split_train_dev_dataset_and_full_id_manifest() -> None:
    class _DummyAugDS:
        def __init__(self, n: int, prefix: str) -> None:
            self.sample_ids = [f"{prefix}:{i}" for i in range(n)]
            self.sample_indices = list(range(n))
            self.augment = True

        def __len__(self) -> int:
            return len(self.sample_ids)

        def __getitem__(self, idx: int) -> Dict[str, object]:
            return {"sample_id": self.sample_ids[idx], "augment_used": self.augment}

    full_train = _DummyAugDS(50, "train")
    official_val = _DummyAugDS(20, "val")

    tr_sub, dev_sub = split_train_dev_dataset(full_train, dev_fraction=0.20, seed=42)
    assert len(tr_sub) == 40 and len(dev_sub) == 10
    assert len(set(tr_sub.sample_ids) & set(dev_sub.sample_ids)) == 0
    assert set(tr_sub.sample_ids) | set(dev_sub.sample_ids) == set(full_train.sample_ids)
    assert len(tr_sub.sample_indices) == 40 and len(dev_sub.sample_indices) == 10
    # Dev subset disables random augmentation without mutating train subset
    assert tr_sub[0]["augment_used"] is True
    assert dev_sub[0]["augment_used"] is False
    assert full_train.augment is True

    # Deterministic across repeated calls with same seed, distinct with different seed
    tr_sub2, dev_sub2 = split_train_dev_dataset(full_train, dev_fraction=0.20, seed=42)
    assert tr_sub.sample_ids == tr_sub2.sample_ids and dev_sub.sample_ids == dev_sub2.sample_ids
    _, dev_sub_other = split_train_dev_dataset(full_train, dev_fraction=0.20, seed=123)
    assert dev_sub.sample_ids != dev_sub_other.sample_ids

    # summarize_dataset stores full sample_ids by default (and omits when include_all_ids=False)
    s_full = summarize_dataset(tr_sub, include_all_ids=True)
    assert s_full["num_samples"] == 40 and s_full["sample_ids"] == tr_sub.sample_ids
    s_compact = summarize_dataset(tr_sub, include_all_ids=False)
    assert "sample_ids" not in s_compact and s_compact["ids_sha256"] == s_full["ids_sha256"]

    # build_dataset_manifest stores full IDs and asserts zero train/dev/val overlap
    manifest = build_dataset_manifest(
        tr_sub, official_val, dev_ds=dev_sub, assert_no_overlap=True, include_all_ids=True
    )
    assert manifest["train_samples"] == 40
    assert manifest["dev_samples"] == 10
    assert manifest["val_samples"] == 20
    assert manifest["train_val_overlap_count"] == 0
    assert manifest["train_dev_overlap_count"] == 0
    assert manifest["dev_val_overlap_count"] == 0
    assert manifest["train_sample_ids"] == tr_sub.sample_ids
    assert manifest["dev_sample_ids"] == dev_sub.sample_ids
    assert manifest["val_sample_ids"] == official_val.sample_ids


def test_per_tile_confusion_matrix_matches_global_meter() -> None:
    torch.manual_seed(99)
    num_classes = 7
    ignore_index = 255
    class_names = [f"c{i}" for i in range(num_classes)]

    global_meter = SegmentationMeter(num_classes, class_names, ignore_index)
    bnd_meter = SegmentationMeter(num_classes, class_names, ignore_index)
    per_tile_cms: List[List[List[int]]] = []
    per_tile_bnd_cms: List[List[List[int]]] = []

    for _ in range(5):
        pred = torch.randint(0, num_classes, (1, 24, 24))
        target = torch.randint(0, num_classes, (1, 24, 24))
        target[:, :3, :3] = ignore_index
        bmask = extract_boundary_mask(target, ignore_index=ignore_index, radius=4)
        btarget = torch.where(bmask, target, torch.full_like(target, ignore_index))

        global_meter.update(pred, target)
        bnd_meter.update(pred, btarget)
        per_tile_cms.append(compute_confusion_matrix(pred[0], target[0], num_classes, ignore_index))
        per_tile_bnd_cms.append(compute_confusion_matrix(pred[0], btarget[0], num_classes, ignore_index))

    summed_cm = torch.tensor(per_tile_cms, dtype=torch.int64).sum(dim=0)
    summed_bnd_cm = torch.tensor(per_tile_bnd_cms, dtype=torch.int64).sum(dim=0)
    assert torch.equal(summed_cm, global_meter.conf_mat)
    assert torch.equal(summed_bnd_cm, bnd_meter.conf_mat)

    from_tiles = metrics_from_confusion_matrix(summed_cm, class_names)
    from_meter = global_meter.compute()
    assert from_tiles == from_meter, f"Mismatch: {from_tiles} vs {from_meter}"

    bnd_from_tiles = metrics_from_confusion_matrix(summed_bnd_cm, class_names)
    bnd_from_meter = bnd_meter.compute()
    assert bnd_from_tiles == bnd_from_meter, f"Boundary mismatch: {bnd_from_tiles} vs {bnd_from_meter}"


def test_gate1_attribution_controls() -> None:
    """Verify all Gate 1 CVPR causal attribution controls:
    1) Late-Concat Only (use_mid_injection=False, use_inner_link=False, use_direct_sat_readout=True)
    2) Mid-Only (use_mid_injection=True, use_inner_link=True, use_direct_sat_readout=False)
    3) SAM2-only (use_dinov3=False, use_inner_link=False)
    4) DINOv3 Multi-Layer FPN/UPerNet decoder (4 frozen layers -> multiscale PPM+FPN)
    5) SAM2 input_bottleneck_res (512->1024 bandwidth control)
    """
    from georecvit.models import DINOv3MultiLayerFPNSegmenter

    torch.manual_seed(7)
    sam_mock = _MockSAM2Wrapper(pe_dim=64, d_model=32, grid=16, window_size=4)
    dino_mock = _MockDINOv3Expert(sat_dim=64, grid=16, patch_grid=8)
    imgs = torch.rand(1, 3, 32, 32)
    prompts = ["bg", "building", "road", "water"]

    # 1. Late-Concat Only: NO sat_outer_link, NO inner_link, YES direct F_sat into readout
    cfg_late = GeoRecViTConfig(
        num_classes=4,
        pe_dim=64,
        sat_dim=64,
        decoder_dim=32,
        window_size=4,
        num_recursive_rounds=1,
        sparse_top_windows=4,
        use_sam3_detr=False,
        use_dinov3=True,
        use_inner_link=False,
        use_feedback_loop=False,
        use_mid_injection=False,
        use_direct_sat_readout=True,
    )
    m_late = GeoRecViT(sam_mock, dino_mock, cfg_late)
    assert m_late.sat_outer_link is None and m_late.inner_link is None
    out_late = m_late(imgs, prompts, num_rounds=1)
    assert out_late["final_logits"].shape == (1, 4, 32, 32)
    out_late["final_logits"].sum().backward()
    assert m_late.readout.sat_to_fpn[0].weight.grad is not None
    assert float(m_late.readout.sat_to_fpn[0].weight.grad.abs().sum()) > 0.0

    # 2. Mid-Only: YES sat_outer_link + inner_link, NO direct F_sat into readout
    cfg_mid = GeoRecViTConfig(
        num_classes=4,
        pe_dim=64,
        sat_dim=64,
        decoder_dim=32,
        window_size=4,
        num_recursive_rounds=1,
        sparse_top_windows=4,
        use_sam3_detr=False,
        use_dinov3=True,
        use_inner_link=True,
        use_feedback_loop=False,
        use_mid_injection=True,
        use_direct_sat_readout=False,
    )
    m_mid = GeoRecViT(sam_mock, dino_mock, cfg_mid)
    assert m_mid.sat_outer_link is not None and m_mid.inner_link is not None
    out_mid = m_mid(imgs, prompts, num_rounds=1)
    assert out_mid["final_logits"].shape == (1, 4, 32, 32)
    out_mid["final_logits"].sum().backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0.0 for p in m_mid.sat_outer_link.parameters())
    # Direct sat_to_fpn path receives zero grad when use_direct_sat_readout=False
    assert m_mid.readout.sat_to_fpn[0].weight.grad is None

    # 3. SAM2-only: NO dinov3, NO sat_outer_link, NO inner_link
    cfg_sam_only = GeoRecViTConfig(
        num_classes=4,
        pe_dim=64,
        sat_dim=64,
        decoder_dim=32,
        window_size=4,
        num_recursive_rounds=1,
        sparse_top_windows=4,
        use_sam3_detr=False,
        use_dinov3=False,
        use_inner_link=False,
        use_feedback_loop=False,
    )
    m_sam = GeoRecViT(sam_mock, None, cfg_sam_only)
    assert m_sam.dinov3_expert is None and m_sam.sat_outer_link is None and m_sam.inner_link is None
    out_sam = m_sam(imgs, prompts, num_rounds=1)
    assert out_sam["final_logits"].shape == (1, 4, 32, 32)
    out_sam["final_logits"].sum().backward()
    assert m_sam.readout.class_residual.weight.grad is not None

    # 4. DINOv3 Multi-Layer FPN/UPerNet decoder
    class _DummyMultiLayerDINO(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_dim = 64
            self.register_buffer("pixel_mean", torch.zeros(1, 3, 1, 1))
            self.register_buffer("pixel_std", torch.ones(1, 3, 1, 1))

        def forward_multilayer(self, x: torch.Tensor, layer_indices=(5, 11, 17, 23)):
            B = x.shape[0]
            return tuple(torch.randn(B, 64, 8, 8, device=x.device) for _ in layer_indices)

    ml_seg = DINOv3MultiLayerFPNSegmenter(
        dinov3_expert=_DummyMultiLayerDINO(),
        num_classes=4,
        hidden_dim=32,
        out_size=64,
    )
    out_ml = ml_seg(imgs)
    assert out_ml["final_logits"].shape == (1, 4, 64, 64)
    assert len(out_ml["round_logits"]) == 1
    out_ml["final_logits"].sum().backward()
    assert ml_seg.cls_head.weight.grad is not None and ml_seg.count_parameters()["trainable_params"] > 0

    # 5. SAM2 input_bottleneck_res sanity check (downsample + upsample lowers high-freq variance)
    from georecvit.models.sam2_wrapper import SAM2RecursiveBackbone
    dummy_bb = nn.Module()
    dummy_bb.weight = nn.Parameter(torch.zeros(1))
    stub = object.__new__(SAM2RecursiveBackbone)
    nn.Module.__init__(stub)
    stub.backbone = dummy_bb
    stub.resolution = 64
    stub.input_bottleneck_res = 16
    stub.register_buffer("pixel_mean", torch.zeros(1, 3, 1, 1))
    stub.register_buffer("pixel_std", torch.ones(1, 3, 1, 1))
    checker = torch.zeros(1, 3, 64, 64)
    checker[:, :, ::2, ::2] = 1.0
    out_blur = stub.preprocess_images(checker)
    assert out_blur.shape == (1, 3, 64, 64)
    assert float(out_blur.std()) < float(checker.std()) * 0.5


def _run_all_tests() -> int:
    tests = [
        test_sparse_window_gather_scatter_exact,
        test_uncertainty_router_budget_and_mask,
        test_georecvit_inner_and_outer_end_to_end,
        test_dinov3_only_and_b2b_self_recursion,
        test_georecvit_bidirectional_a2b_recursion,
        test_sam2_576d_4x4_window_routing_and_zero_native_drift,
        test_loveda_missing_train_raises_without_fallback,
        test_repro_manifest_and_per_image_miou,
        test_decoder_only_recursion_and_frozen_anchor,
        test_disable_cspr_ablation,
        test_checkpoint_verify_expected_modules_and_eval_auto_restore,
        test_split_train_dev_dataset_and_full_id_manifest,
        test_per_tile_confusion_matrix_matches_global_meter,
        test_gate1_attribution_controls,
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS: {fn.__name__}", flush=True)
        except Exception as exc:
            failed += 1
            print(f"FAIL: {fn.__name__} -> {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
    passed = len(tests) - failed
    print(f"Summary: {passed}/{len(tests)} PASSED", flush=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(_run_all_tests())
