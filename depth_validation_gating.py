"""Depth validation and gated fill for TSDF fusion.

This module is the shared gating implementation for monocular depth
sources (MapAnything, Depth Pro 2, and any later source that supplies
depth, confidence, and validity maps). It was ported into this
repository from the run deployment, where it previously lived only
beside the TSDF stage; its behavior is unchanged by the move.

Two steps run over every view:

- Step 1, validation: candidate depth is cross-checked against
  splat-rendered depth on high-opacity pixels. Pixels where the splat
  sits far in front of the candidate, or where the two disagree
  severely, are flagged as likely floaters and can be masked out of
  the splat depth before fusion.
- Step 2, gated fill: pixels the splat does not cover confidently
  (accumulated opacity below the configured threshold) may be filled
  from the candidate depth, but only where the candidate is valid,
  inside the scene depth range, away from depth edges, above the
  confidence threshold, and never on sky.

One global scale reconciles the candidate depth against the splat
depth across all views. Per-view scales are computed only as a drift
diagnostic and are never applied. Splat-rendered depth stays the
primary fusion source wherever it covers a pixel.

Requires NumPy and OpenCV (the ``mesh`` optional dependency group).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np


@dataclass
class GateConfig:
    # Scene depth bounds in splat/COLMAP units (set from scene AABB or splat percentiles)
    d_min: float = 1.0
    d_max: float = 250.0

    # Opacity thresholds
    splat_valid_opacity: float = 0.50       # Below this -> splat unconfident (eligible for fill)
    scale_fit_opacity: float = 0.90         # Strict opacity for global scale reconciliation

    # MapAnything low-res edge-cliff guard (prevents 518px->1887px flying pixels & false flags)
    ma_edge_rel_thresh: float = 0.06        # 6% neighbor jump in low-res depth = depth cliff
    ma_edge_dilate_lr_px: int = 2           # 2 low-res px ≈ 7 full-res px exclusion band

    # Confidence percentile thresholds (computed globally across all 153 views' valid MA pixels)
    scale_conf_percentile: float = 50.0     # Top 50% MA confidence for global scale fit
    val_conf_percentile: float = 30.0       # Top 70% MA confidence for Step 1 validation
    fill_conf_percentile: float = 40.0      # Top 60% MA confidence for Step 2 gated fill

    # Step 1: Validation / floater detection
    floater_rel_thresh: float = 0.25        # Splat >25% closer than MA -> likely floater
    general_disagree_rel_thresh: float = 0.35  # Severe bidirectional disagreement
    mask_floaters_from_splat: bool = True   # Zero out flagged floaters before TSDF fusion
    min_floater_blob_px: int = 64           # Ignore tiny speckles (<64 full-res px ≈ 8x8)

    # Step 2: Gated fill behavior
    fill_removed_floaters: bool = False     # False = strictly fill only opacity < 0.5 pixels


@dataclass
class ViewDepthBundle:
    splat_only_depth: np.ndarray        # (H, W) float32; 0.0 = invalid for Open3D TSDF
    splat_plus_fill_depth: np.ndarray   # (H, W) float32; 0.0 = invalid for Open3D TSDF
    floater_mask: np.ndarray            # (H, W) bool (Step 1 flags)
    fill_mask: np.ndarray               # (H, W) bool (Step 2 filled pixels)
    stats: dict


def _lowres_safe_interior(
    ma_depth: np.ndarray,
    ma_valid: np.ndarray,
    edge_rel_thresh: float,
    dilate_px: int,
) -> np.ndarray:
    """
    Compute a conservative low-res mask excluding invalid pixels, sky/ambiguous regions,
    and depth discontinuities. Eroding/dilating in low-res ensures bilinear upsampling
    only ever blends smooth same-surface neighbors (zero interpolated flying pixels).
    """
    d = np.where(ma_valid & (ma_depth > 0), ma_depth, 0.0).astype(np.float32)
    kernel3 = np.ones((3, 3), dtype=np.uint8)

    # Local min/max depth in 3x3 neighborhood
    d_max_nb = cv2.dilate(d, kernel3)
    d_min_nb = cv2.erode(np.where(d > 0, d, 1e9).astype(np.float32), kernel3)
    rel_jump = (d_max_nb - d_min_nb) / np.maximum(d_min_nb, 1e-6)
    is_edge = (rel_jump > edge_rel_thresh) | (~ma_valid) | (d <= 0)

    if dilate_px > 0:
        k = 2 * dilate_px + 1
        bad = cv2.dilate(is_edge.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    else:
        bad = is_edge

    # Erode 1 extra low-res pixel so every 2x2 bilinear footprint lies strictly inside safe interior
    safe = ~bad
    safe_for_bilinear = cv2.erode(safe.astype(np.uint8), kernel3) > 0
    return safe_for_bilinear


def _upsample_ma_safe(
    ma_depth: np.ndarray,
    ma_conf: np.ndarray,
    ma_safe_lr: np.ndarray,
    target_hw: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Upsample MapAnything depth/conf to full splat resolution (H_full, W_full).
    Bilinear interpolation is strictly gated to `ma_safe_lr`, where all 4 source
    neighbors belong to the same smooth surface.
    """
    h_full, w_full = target_hw
    depth_full = cv2.resize(ma_depth.astype(np.float32), (w_full, h_full), interpolation=cv2.INTER_LINEAR)
    conf_full = cv2.resize(ma_conf.astype(np.float32), (w_full, h_full), interpolation=cv2.INTER_LINEAR)
    safe_full = cv2.resize(ma_safe_lr.astype(np.uint8), (w_full, h_full), interpolation=cv2.INTER_NEAREST) > 0
    depth_full = np.where(safe_full, depth_full, 0.0).astype(np.float32)
    return depth_full, conf_full, safe_full


def _remove_small_blobs(mask: np.ndarray, min_area: int) -> np.ndarray:
    if min_area <= 1 or not np.any(mask):
        return mask
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False  # background
    return keep[labels]


def validate_and_gate_all_views(
    splat_depths: Sequence[np.ndarray],        # N x (H, W) float32 (use MEDIAN depth from gsplat)
    splat_opacities: Sequence[np.ndarray],     # N x (H, W) float32 in [0, 1]
    ma_depths: Sequence[np.ndarray],           # N x (H_ma, W_ma) float32
    ma_confs: Sequence[np.ndarray],            # N x (H_ma, W_ma) float32
    ma_valids: Sequence[np.ndarray],           # N x (H_ma, W_ma) bool
    sky_masks: Sequence[np.ndarray] | None = None,  # Optional N x (H, W) bool (True = sky)
    cfg: GateConfig = GateConfig(),
    rng_seed: int = 42,
) -> tuple[list[ViewDepthBundle], dict]:
    """
    Executes:
      Pass A: Compute global confidence thresholds + ONE global scale across all views.
      Pass B: Step 1 (Validation / floater detection) + Step 2 (Gated fill).
    Returns per-view depth bundles and global metadata summary.
    """
    n = len(splat_depths)
    rng = np.random.default_rng(rng_seed)

    # Precompute low-res safe interior masks & global confidence percentiles
    ma_safe_lr_list: list[np.ndarray] = []
    conf_samples: list[np.ndarray] = []

    for i in range(n):
        safe_lr = _lowres_safe_interior(
            ma_depths[i], ma_valids[i], cfg.ma_edge_rel_thresh, cfg.ma_edge_dilate_lr_px
        )
        ma_safe_lr_list.append(safe_lr)
        c_valid = ma_confs[i][safe_lr]
        if c_valid.size > 0:
            if c_valid.size > 20_000:
                c_valid = rng.choice(c_valid, size=20_000, replace=False)
            conf_samples.append(c_valid)

    all_conf = np.concatenate(conf_samples)
    scale_conf_thr = float(np.percentile(all_conf, cfg.scale_conf_percentile))
    val_conf_thr = float(np.percentile(all_conf, cfg.val_conf_percentile))
    fill_conf_thr = float(np.percentile(all_conf, cfg.fill_conf_percentile))

    # --- Pass A: One global scale reconciled against splat depth across ALL views ---
    ratio_samples: list[np.ndarray] = []
    per_view_median_ratios: list[float] = []

    for i in range(n):
        h, w = splat_depths[i].shape
        d_ma_full, c_ma_full, safe_full = _upsample_ma_safe(
            ma_depths[i], ma_confs[i], ma_safe_lr_list[i], (h, w)
        )
        not_sky = ~sky_masks[i] if sky_masks is not None else np.ones((h, w), dtype=bool)
        d_sp = splat_depths[i]
        op = splat_opacities[i]

        corr = (
            (op >= cfg.scale_fit_opacity)
            & (d_sp >= cfg.d_min)
            & (d_sp <= cfg.d_max)
            & safe_full
            & (c_ma_full >= scale_conf_thr)
            & (d_ma_full > 1e-5)
            & not_sky
        )
        if np.any(corr):
            ratios = d_sp[corr] / d_ma_full[corr]
            per_view_median_ratios.append(float(np.median(ratios)))
            if ratios.size > 15_000:
                ratios = rng.choice(ratios, size=15_000, replace=False)
            ratio_samples.append(ratios)
        else:
            per_view_median_ratios.append(float("nan"))

    all_ratios = np.concatenate(ratio_samples)
    global_scale = float(np.median(all_ratios))
    mad = float(np.median(np.abs(all_ratios - global_scale)))
    # Diagnostic: check if scale drifted across views (never apply per-view scale!)
    valid_view_ratios = np.array([r for r in per_view_median_ratios if np.isfinite(r)])
    view_ratio_cv = float(np.std(valid_view_ratios) / (np.mean(valid_view_ratios) + 1e-8))

    # --- Pass B: Step 1 (Validation) & Step 2 (Gated Fill) ---
    bundles: list[ViewDepthBundle] = []
    total_splat_px = 0
    total_floater_px = 0
    total_fill_px = 0

    for i in range(n):
        d_sp = splat_depths[i].astype(np.float32)
        op = splat_opacities[i].astype(np.float32)
        h, w = d_sp.shape
        not_sky = ~sky_masks[i] if sky_masks is not None else np.ones((h, w), dtype=bool)

        d_ma_full, c_ma_full, safe_full = _upsample_ma_safe(
            ma_depths[i] * global_scale, ma_confs[i], ma_safe_lr_list[i], (h, w)
        )

        splat_in_range = (op >= cfg.splat_valid_opacity) & (d_sp >= cfg.d_min) & (d_sp <= cfg.d_max) & not_sky

        # Step 1: Validation against independent MapAnything depth
        val_domain = splat_in_range & safe_full & (c_ma_full >= val_conf_thr) & (d_ma_full > 1e-5)
        rel_err = np.zeros((h, w), dtype=np.float32)
        if np.any(val_domain):
            denom = np.maximum(np.minimum(d_sp[val_domain], d_ma_full[val_domain]), 1e-6)
            rel_err[val_domain] = np.abs(d_sp[val_domain] - d_ma_full[val_domain]) / denom

        # Splat significantly closer than MA (classic floating artifact) OR severe disagreement
        floater_raw = val_domain & (
            (d_sp < d_ma_full * (1.0 - cfg.floater_rel_thresh))
            | (rel_err > cfg.general_disagree_rel_thresh)
        )
        floater_mask = _remove_small_blobs(floater_raw, cfg.min_floater_blob_px)

        # Cleaned splat-only depth (0.0 = invalid for Open3D TSDF)
        if cfg.mask_floaters_from_splat:
            splat_keep = splat_in_range & (~floater_mask)
        else:
            splat_keep = splat_in_range
        splat_only_depth = np.where(splat_keep, d_sp, 0.0).astype(np.float32)

        # Step 2: Gated fill (strictly unconfident splat pixels, valid MA, in range, never sky)
        if cfg.fill_removed_floaters:
            eligible_for_fill = (op < cfg.splat_valid_opacity) | floater_mask
        else:
            eligible_for_fill = op < cfg.splat_valid_opacity

        fill_mask = (
            eligible_for_fill
            & safe_full
            & (c_ma_full >= fill_conf_thr)
            & (d_ma_full >= cfg.d_min)
            & (d_ma_full <= cfg.d_max)
            & not_sky
        )
        splat_plus_fill_depth = np.where(fill_mask, d_ma_full, splat_only_depth).astype(np.float32)

        n_sp = int(splat_in_range.sum())
        n_fl = int(floater_mask.sum())
        n_fi = int(fill_mask.sum())
        total_splat_px += n_sp
        total_floater_px += n_fl
        total_fill_px += n_fi

        bundles.append(
            ViewDepthBundle(
                splat_only_depth=splat_only_depth,
                splat_plus_fill_depth=splat_plus_fill_depth,
                floater_mask=floater_mask,
                fill_mask=fill_mask,
                stats={
                    "view_idx": i,
                    "splat_valid_px": n_sp,
                    "floater_flagged_px": n_fl,
                    "floater_frac": round(n_fl / max(n_sp, 1), 5),
                    "fill_added_px": n_fi,
                    "median_val_rel_err": round(float(np.median(rel_err[val_domain])), 4)
                    if np.any(val_domain)
                    else None,
                    "view_scale_ratio_diagnostic": round(per_view_median_ratios[i], 5)
                    if np.isfinite(per_view_median_ratios[i])
                    else None,
                },
            )
        )

    # Rank worst views by floater fraction for rapid visual QA
    worst_views = sorted(bundles, key=lambda b: b.stats["floater_frac"], reverse=True)[:10]

    global_meta = {
        "global_scale": round(global_scale, 6),
        "global_scale_mad": round(mad, 6),
        "per_view_ratio_cv": round(view_ratio_cv, 5),  # >0.05 warrants inspecting chunk/pose consistency
        "confidence_thresholds": {
            "scale_fit": round(scale_conf_thr, 4),
            "validation": round(val_conf_thr, 4),
            "gated_fill": round(fill_conf_thr, 4),
        },
        "total_splat_valid_px": total_splat_px,
        "total_floater_flagged_px": total_floater_px,
        "global_floater_frac": round(total_floater_px / max(total_splat_px, 1), 5),
        "total_fill_added_px": total_fill_px,
        "fill_to_splat_ratio": round(total_fill_px / max(total_splat_px, 1), 5),
        "top_10_flagged_views": [
            {"view_idx": b.stats["view_idx"], "floater_frac": b.stats["floater_frac"]}
            for b in worst_views
        ],
    }

    return bundles, global_meta
