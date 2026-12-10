"""Small test-pack multi-model prediction CSV exporter and GT/TP/FP/FN comparison visualizer."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from PIL import Image
from torchvision.transforms import functional as F

from src.config import ExperimentConfig, load_config, validate_controlled_configs
from src.dataset import UAV_LABEL
from src.eval import compute_fixed_threshold_counts, load_checkpoint, resolve_device
from src.model import build_model
from src.prepare_data import IMAGE_EXTENSIONS, parse_voc_xml

PREDICTION_CSV_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "run_name",
    "checkpoint_name",
    "orig_w",
    "orig_h",
    "gt_count",
    "gt_boxes",
    "pred_count",
    "pred_boxes",
    "pred_scores",
    "tp",
    "fp",
    "fn",
)

COLOR_GT = "#00C853"  # Green solid
COLOR_TP = "#1E88E5"  # Blue solid
COLOR_FP = "#E53935"  # Red dashed
COLOR_FN = "#FFB300"  # Amber missed GT


def _is_strict_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_thresholds(score_thresh: float, iou_thresh: float) -> tuple[float, float]:
    if (
        not _is_strict_number(score_thresh)
        or not math.isfinite(float(score_thresh))
        or not (0.0 <= float(score_thresh) <= 1.0)
    ):
        raise ValueError(f"score_thresh must be a finite number in [0.0, 1.0], got {score_thresh!r}")
    if (
        not _is_strict_number(iou_thresh)
        or not math.isfinite(float(iou_thresh))
        or not (0.0 < float(iou_thresh) <= 1.0)
    ):
        raise ValueError(f"iou_thresh must be a finite number in (0.0, 1.0], got {iou_thresh!r}")
    return float(score_thresh), float(iou_thresh)


def _round_boxes(boxes: Sequence[Sequence[float]] | np.ndarray) -> list[list[float]]:
    return [[round(float(c), 4) for c in box] for box in boxes]


def _round_scores(scores: Sequence[float] | np.ndarray) -> list[float]:
    return [round(float(s), 6) for s in scores]


def _load_test_pack_samples(test_pack_dir: Path) -> list[dict[str, Any]]:
    """Discover and validate all image + Pascal VOC XML pairs in ``test_pack_dir``."""
    img_dir = test_pack_dir / "img"
    xml_dir = test_pack_dir / "xml"
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Test-pack image directory not found: {img_dir}")
    if not xml_dir.is_dir():
        raise FileNotFoundError(f"Test-pack XML directory not found: {xml_dir}")

    img_paths = sorted(
        (p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda p: (p.stem, p.name),
    )
    if not img_paths:
        raise ValueError(f"No images found in test-pack directory: {img_dir}")

    samples: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for img_path in img_paths:
        sample_id = img_path.stem
        if sample_id in seen_ids:
            raise ValueError(f"Duplicate sample_id {sample_id!r} in '{img_dir}'")
        seen_ids.add(sample_id)

        xml_path = xml_dir / f"{sample_id}.xml"
        if not xml_path.is_file():
            raise FileNotFoundError(
                f"Missing annotation XML for test-pack image '{img_path.name}': {xml_path}"
            )

        with Image.open(img_path) as pil_img:
            rgb_img = pil_img.convert("RGB")
        orig_w, orig_h = rgb_img.size
        gt_boxes, _ = parse_voc_xml(xml_path, img_width=orig_w, img_height=orig_h)
        samples.append(
            {
                "sample_id": sample_id,
                "img_path": img_path,
                "orig_w": int(orig_w),
                "orig_h": int(orig_h),
                "gt_boxes": np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4),
            }
        )

    return samples


def _draw_box_rect(
    ax: plt.Axes,
    box: Sequence[float],
    *,
    edgecolor: str,
    linestyle: str,
    linewidth: float,
    pad: float = 0.0,
    zorder: float = 3.0,
) -> None:
    """Draw a single bounding-box rectangle without text labels."""
    x1, y1, x2, y2 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    rect = patches.Rectangle(
        (x1 - pad, y1 - pad),
        max(0.0, (x2 - x1) + 2.0 * pad),
        max(0.0, (y2 - y1) + 2.0 * pad),
        linewidth=linewidth,
        edgecolor=edgecolor,
        facecolor="none",
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(rect)


def _rect_intersection_area(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return (ix2 - ix1) * (iy2 - iy1)


def _expand_rect(
    rect: tuple[float, float, float, float],
    pad_x: float,
    pad_y: float,
) -> tuple[float, float, float, float]:
    return (rect[0] - pad_x, rect[1] - pad_y, rect[2] + pad_x, rect[3] + pad_y)


def _nearest_points_between_rects(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> tuple[tuple[float, float], tuple[float, float], float]:
    """Return closest boundary points between axis-aligned rects ``a`` and ``b`` and their distance."""
    acx, acy = 0.5 * (a[0] + a[2]), 0.5 * (a[1] + a[3])
    bcx, bcy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])

    ax_pt = min(max(bcx, a[0]), a[2])
    ay_pt = min(max(bcy, a[1]), a[3])
    bx_pt = min(max(ax_pt, b[0]), b[2])
    by_pt = min(max(ay_pt, b[1]), b[3])
    # Refine point on a toward chosen point on b
    ax_pt = min(max(bx_pt, a[0]), a[2])
    ay_pt = min(max(by_pt, a[1]), a[3])
    dist = math.hypot(ax_pt - bx_pt, ay_pt - by_pt)
    return (ax_pt, ay_pt), (bx_pt, by_pt), dist


def _estimate_label_footprint(
    text: str,
    fontsize: float,
    ax_w_in: float,
    ax_h_in: float,
    x_span: float,
    y_span: float,
) -> tuple[float, float]:
    """Estimate pill label width and height in data coordinates with tight safety margin."""
    width_pt = (len(text) * 0.54 + 0.95) * fontsize
    height_pt = 1.56 * fontsize
    lw = (width_pt / 72.0) / max(ax_w_in, 1e-6) * x_span
    lh = (height_pt / 72.0) / max(ax_h_in, 1e-6) * y_span
    return lw, lh


def _segment_intersects_rect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    rect: tuple[float, float, float, float],
) -> bool:
    """Return True if line segment ``p1 -> p2`` intersects axis-aligned ``rect`` (Liang-Barsky)."""
    x1, y1 = p1
    x2, y2 = p2
    rx1, ry1, rx2, ry2 = rect
    dx = x2 - x1
    dy = y2 - y1

    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, x1 - rx1),
        (dx, rx2 - x1),
        (-dy, y1 - ry1),
        (dy, ry2 - y1),
    ):
        if abs(p) < 1e-12:
            if q < 0.0:
                return False
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 <= t1


def _rects_nearly_equal(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    tol: float = 1e-3,
) -> bool:
    return (
        abs(a[0] - b[0]) <= tol
        and abs(a[1] - b[1]) <= tol
        and abs(a[2] - b[2]) <= tol
        and abs(a[3] - b[3]) <= tol
    )


def _place_non_overlapping_labels(
    ax: plt.Axes,
    items: Sequence[dict[str, Any]],
    *,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    ax_w_in: float,
    ax_h_in: float,
    fontsize: float,
    box_rects: Sequence[tuple[float, float, float, float]],
    avoid_rects: Sequence[tuple[float, float, float, float]] = (),
) -> list[tuple[float, float, float, float]]:
    """Deterministically place pill labels outside boxes without pill, box, badge, or leader collisions.

    Expects ``items`` pre-sorted by display priority (TP -> FP -> FN). Evaluates exterior
    offsets around the anchor box, exterior offsets around the cluster bounding box, and a
    2D interior fallback grid, scoring against pill/badge/box overlap, leader-line crossings,
    and natural outward orientation relative to the cluster centroid.
    """
    xmin, xmax = min(xlim[0], xlim[1]), max(xlim[0], xlim[1])
    ymin, ymax = min(ylim[0], ylim[1]), max(ylim[0], ylim[1])
    x_span = max(xmax - xmin, 1e-6)
    y_span = max(ymax - ymin, 1e-6)
    bound_pad_x = 0.012 * x_span
    bound_pad_y = 0.015 * y_span

    all_anchors = [
        (float(it["box"][0]), float(it["box"][1]), float(it["box"][2]), float(it["box"][3]))
        for it in items
    ]
    if all_anchors:
        mean_cx = sum(0.5 * (b[0] + b[2]) for b in all_anchors) / len(all_anchors)
        mean_cy = sum(0.5 * (b[1] + b[3]) for b in all_anchors) / len(all_anchors)
    else:
        mean_cx = 0.5 * (xmin + xmax)
        mean_cy = 0.5 * (ymin + ymax)

    cluster_source = list(box_rects) if box_rects else all_anchors
    if cluster_source:
        cxmin = min(r[0] for r in cluster_source)
        cymin = min(r[1] for r in cluster_source)
        cxmax = max(r[2] for r in cluster_source)
        cymax = max(r[3] for r in cluster_source)
    else:
        cxmin, cymin, cxmax, cymax = xmin, ymin, xmax, ymax

    placed_rects: list[tuple[float, float, float, float]] = []
    placed_leaders: list[tuple[tuple[float, float], tuple[float, float]]] = []

    for item, anchor in zip(items, all_anchors):
        text = str(item["text"])
        color = str(item["color"])
        bx1, by1, bx2, by2 = anchor

        lw, lh = _estimate_label_footprint(text, fontsize, ax_w_in, ax_h_in, x_span, y_span)
        gx = max(0.010 * x_span, 0.16 * lh)
        gy = max(0.012 * y_span, 0.24 * lh)
        pill_pad_x = 0.10 * lh
        pill_pad_y = 0.14 * lh
        box_pad_x = 0.06 * lh
        box_pad_y = 0.08 * lh

        other_boxes = [
            br
            for br in box_rects
            if not _rects_nearly_equal(br, anchor)
            and not (
                br[0] <= bx1 + 2.5
                and br[1] <= by1 + 2.5
                and br[2] >= bx2 - 2.5
                and br[3] >= by2 - 2.5
                and abs((br[2] - br[0]) - (bx2 - bx1)) <= 5.0
                and abs((br[3] - br[1]) - (by2 - by1)) <= 5.0
            )
        ]

        candidates_xy: list[tuple[float, float]] = [
            # Primary exterior positions around the individual anchor box
            (bx1, by1 - gy - lh),
            (bx1, by2 + gy),
            (bx2 - lw, by1 - gy - lh),
            (bx2 - lw, by2 + gy),
            (0.5 * (bx1 + bx2) - 0.5 * lw, by1 - gy - lh),
            (0.5 * (bx1 + bx2) - 0.5 * lw, by2 + gy),
            (bx2 + gx, by1),
            (bx1 - gx - lw, by1),
            (bx2 + gx, by2 - lh),
            (bx1 - gx - lw, by2 - lh),
            (bx2 + gx, 0.5 * (by1 + by2) - 0.5 * lh),
            (bx1 - gx - lw, 0.5 * (by1 + by2) - 0.5 * lh),
            # Exterior positions around the full box cluster bounding box
            (cxmin, cymin - gy - lh),
            (cxmax - lw, cymin - gy - lh),
            (0.5 * (cxmin + cxmax) - 0.5 * lw, cymin - gy - lh),
            (cxmin, cymax + gy),
            (cxmax - lw, cymax + gy),
            (0.5 * (cxmin + cxmax) - 0.5 * lw, cymax + gy),
            (cxmax + gx, cymin),
            (cxmax + gx, cymax - lh),
            (cxmax + gx, 0.5 * (cymin + cymax) - 0.5 * lh),
            (cxmin - gx - lw, cymin),
            (cxmin - gx - lw, cymax - lh),
            (cxmin - gx - lw, 0.5 * (cymin + cymax) - 0.5 * lh),
        ]

        # Stacked tiers around both anchor box and cluster bounding box
        step_y = lh + gy
        step_x = lw + gx
        for k in range(1, 5):
            candidates_xy.extend(
                [
                    (bx1, by1 - gy - lh - k * step_y),
                    (bx1, by2 + gy + k * step_y),
                    (bx2 - lw, by1 - gy - lh - k * step_y),
                    (bx2 - lw, by2 + gy + k * step_y),
                    (cxmin, cymin - gy - lh - k * step_y),
                    (cxmin, cymax + gy + k * step_y),
                    (cxmax - lw, cymin - gy - lh - k * step_y),
                    (cxmax - lw, cymax + gy + k * step_y),
                    (cxmax + gx, cymin - k * step_y),
                    (cxmax + gx, cymax - lh + k * step_y),
                    (cxmin - gx - lw, cymin - k * step_y),
                    (cxmin - gx - lw, cymax - lh + k * step_y),
                ]
            )
        for k in range(1, 3):
            candidates_xy.extend(
                [
                    (cxmax + gx + k * step_x, cymin),
                    (cxmax + gx + k * step_x, cymax - lh),
                    (cxmin - gx - lw - k * step_x, cymin),
                    (cxmin - gx - lw - k * step_x, cymax - lh),
                ]
            )

        max_tx1 = max(xmin + bound_pad_x, xmax - bound_pad_x - lw)
        max_ty1 = max(ymin + bound_pad_y, ymax - bound_pad_y - lh)

        # Deterministic 7x7 interior fallback grid so dense corner clusters always find clean space
        grid_n = 7
        for ix in range(grid_n):
            fx = ix / float(grid_n - 1)
            gx_pos = xmin + bound_pad_x + fx * (max_tx1 - (xmin + bound_pad_x))
            for iy in range(grid_n):
                fy = iy / float(grid_n - 1)
                gy_pos = ymin + bound_pad_y + fy * (max_ty1 - (ymin + bound_pad_y))
                candidates_xy.append((gx_pos, gy_pos))

        best_rect: tuple[float, float, float, float] | None = None
        best_score: tuple[float, ...] | None = None
        best_leader: tuple[tuple[float, float], tuple[float, float], float] | None = None
        acx, acy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
        diag = math.hypot(x_span, y_span)

        # Deduplicate clamped candidates while preserving deterministic order
        seen_xy: set[tuple[float, float]] = set()
        for raw_tx1, raw_ty1 in candidates_xy:
            tx1 = min(max(raw_tx1, xmin + bound_pad_x), max_tx1)
            ty1 = min(max(raw_ty1, ymin + bound_pad_y), max_ty1)
            key_xy = (round(tx1, 3), round(ty1, 3))
            if key_xy in seen_xy:
                continue
            seen_xy.add(key_xy)

            cand = (tx1, ty1, tx1 + lw, ty1 + lh)
            cand_padded = _expand_rect(cand, pill_pad_x, pill_pad_y)
            cand_box_pad = _expand_rect(cand, box_pad_x, box_pad_y)

            pill_ov = sum(_rect_intersection_area(cand_padded, pr) for pr in placed_rects)
            avoid_ov = sum(_rect_intersection_area(cand_padded, ar) for ar in avoid_rects)
            box_ov = sum(_rect_intersection_area(cand_box_pad, br) for br in box_rects)

            p_pt, b_pt, gap_dist = _nearest_points_between_rects(cand, anchor)
            draws_leader = gap_dist > 0.65 * lh
            leader_cross = 0.0
            if draws_leader:
                for ob in other_boxes:
                    if _segment_intersects_rect(p_pt, b_pt, ob):
                        leader_cross += 1.0
                for pr in placed_rects:
                    if _segment_intersects_rect(p_pt, b_pt, pr):
                        leader_cross += 1.0
                for ar in avoid_rects:
                    if _segment_intersects_rect(p_pt, b_pt, ar):
                        leader_cross += 1.0
            for prev_p1, prev_p2 in placed_leaders:
                if _segment_intersects_rect(prev_p1, prev_p2, cand_padded):
                    leader_cross += 1.0

            ccx, ccy = 0.5 * (cand[0] + cand[2]), 0.5 * (cand[1] + cand[3])
            # Encourage multi-box labels to stay on their anchor's outward side of cluster mean
            side_penalty = 0.0
            if len(all_anchors) > 1:
                if acy < mean_cy - 1.0 and ccy > acy:
                    side_penalty += 1.0
                elif acy > mean_cy + 1.0 and ccy < acy:
                    side_penalty += 1.0
                if acx < mean_cx - 1.0 and ccx > acx + 0.5 * lw:
                    side_penalty += 0.35
                elif acx > mean_cx + 1.0 and ccx < acx - 0.5 * lw:
                    side_penalty += 0.35

            norm_dist = math.hypot(ccx - acx, ccy - acy) / max(diag, 1e-6)

            score = (
                1.0 if pill_ov > 0.0 else 0.0,
                pill_ov,
                1.0 if avoid_ov > 0.0 else 0.0,
                avoid_ov,
                1.0 if box_ov > 0.0 else 0.0,
                box_ov,
                leader_cross,
                side_penalty,
                norm_dist,
            )
            if best_score is None or score < best_score:
                best_score = score
                best_rect = cand
                best_leader = (p_pt, b_pt, gap_dist)

        assert best_rect is not None and best_leader is not None
        placed_rects.append(best_rect)

        p_pt, b_pt, gap_dist = best_leader
        if gap_dist > 0.65 * lh:
            placed_leaders.append((p_pt, b_pt))
            ax.plot(
                [p_pt[0], b_pt[0]],
                [p_pt[1], b_pt[1]],
                color="white",
                linewidth=1.5,
                alpha=0.65,
                zorder=5.2,
                solid_capstyle="round",
            )
            ax.plot(
                [p_pt[0], b_pt[0]],
                [p_pt[1], b_pt[1]],
                color=color,
                linewidth=0.85,
                alpha=0.92,
                zorder=5.4,
                solid_capstyle="round",
            )

        cx = 0.5 * (best_rect[0] + best_rect[2])
        cy = 0.5 * (best_rect[1] + best_rect[3])
        ax.text(
            cx,
            cy,
            text,
            color="white",
            fontsize=fontsize,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=6.0,
            bbox={
                "facecolor": color,
                "alpha": 0.88,
                "edgecolor": "white",
                "linewidth": 0.45,
                "boxstyle": "round,pad=0.18",
            },
        )

    return placed_rects


def _compute_zoom_inset_spec(
    gt_boxes: np.ndarray,
    run_panels: Sequence[dict[str, Any]],
    orig_w: int,
    orig_h: int,
) -> dict[str, Any] | None:
    """Compute pixel-aligned 4x-6x opposite-corner zoom inset spec for tiny/compact targets.

    Triggered purely by target/cluster geometry (no hardcoded sample IDs):
    - at least one GT box exists
    - largest GT box relative area ratio <= 0.0005
    - sample-wide GT + prediction union fits cleanly inside 80% of the 4x inset crop window
    """
    if len(gt_boxes) == 0 or orig_w <= 0 or orig_h <= 0:
        return None

    img_area = float(orig_w) * float(orig_h)
    max_gt_ratio = max(
        max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1])) / img_area
        for b in gt_boxes
    )
    if max_gt_ratio > 0.0005:
        return None

    all_boxes: list[Sequence[float]] = [b.tolist() for b in gt_boxes]
    for panel in run_panels:
        all_boxes.extend(panel["tp_boxes"])
        all_boxes.extend(panel["fp_boxes"])

    ux1 = min(float(b[0]) for b in all_boxes)
    uy1 = min(float(b[1]) for b in all_boxes)
    ux2 = max(float(b[2]) for b in all_boxes)
    uy2 = max(float(b[3]) for b in all_boxes)
    union_w = max(0.0, ux2 - ux1)
    union_h = max(0.0, uy2 - uy1)

    inset_frac = 0.42
    aspect = float(orig_w) / float(orig_h)
    # Keep effective magnification within [4.0x, 5.5x] (strictly inside 4x-6x target)
    min_crop_w = inset_frac * float(orig_w) / 5.5
    max_crop_w = inset_frac * float(orig_w) / 4.0
    max_crop_h = max_crop_w / aspect

    if union_w > 0.80 * max_crop_w or union_h > 0.80 * max_crop_h:
        return None

    desired_w = max(union_w + 115.0, (union_h + 70.0) * aspect)
    crop_w = min(max_crop_w, max(min_crop_w, desired_w))
    crop_h = crop_w / aspect

    ucx = 0.5 * (ux1 + ux2)
    ucy = 0.5 * (uy1 + uy2)
    cx1 = min(max(0.0, ucx - 0.5 * crop_w), max(0.0, float(orig_w) - crop_w))
    cy1 = min(max(0.0, ucy - 0.5 * crop_h), max(0.0, float(orig_h) - crop_h))
    cx2 = min(float(orig_w), cx1 + crop_w)
    cy2 = min(float(orig_h), cy1 + crop_h)

    rcx = ucx / float(orig_w)
    rcy = ucy / float(orig_h)
    x0 = 0.02 if rcx >= 0.50 else (1.0 - inset_frac - 0.02)
    y0 = 0.03 if rcy <= 0.50 else (1.0 - inset_frac - 0.03)

    # Convert axes-fraction inset rectangle [x0, y0, inset_frac, inset_frac] to image data coords
    ix1 = x0 * float(orig_w)
    ix2 = (x0 + inset_frac) * float(orig_w)
    iy1 = (1.0 - (y0 + inset_frac)) * float(orig_h)
    iy2 = (1.0 - y0) * float(orig_h)

    zoom = (inset_frac * float(orig_w)) / max(cx2 - cx1, 1e-6)
    return {
        "crop_rect": (cx1, cy1, cx2, cy2),
        "inset_bounds": [x0, y0, inset_frac, inset_frac],
        "inset_data_rect": (ix1, iy1, ix2, iy2),
        "zoom": zoom,
    }


def _draw_roi_and_connectors(
    ax: plt.Axes,
    crop_rect: tuple[float, float, float, float],
    inset_data_rect: tuple[float, float, float, float],
) -> None:
    """Draw a high-contrast dashed ROI outline and non-crossing connector lines to the inset."""
    cx1, cy1, cx2, cy2 = crop_rect
    ix1, iy1, ix2, iy2 = inset_data_rect

    # High-contrast dashed ROI rectangle (white underlay + dark dashed overlay)
    _draw_box_rect(
        ax,
        crop_rect,
        edgecolor="white",
        linestyle="-",
        linewidth=1.6,
        zorder=4.0,
    )
    _draw_box_rect(
        ax,
        crop_rect,
        edgecolor="#1A1A1A",
        linestyle="--",
        linewidth=0.95,
        zorder=4.1,
    )

    # Connect two opposite outer corners based on relative quadrant between ROI and inset
    inset_is_left = (ix1 + ix2) < (cx1 + cx2)
    inset_is_above = (iy1 + iy2) < (cy1 + cy2)
    if inset_is_left and inset_is_above:
        pairs = [((cx1, cy2), (ix1, iy2)), ((cx2, cy1), (ix2, iy1))]
    elif (not inset_is_left) and inset_is_above:
        pairs = [((cx1, cy1), (ix1, iy1)), ((cx2, cy2), (ix2, iy2))]
    elif inset_is_left and (not inset_is_above):
        pairs = [((cx1, cy1), (ix1, iy1)), ((cx2, cy2), (ix2, iy2))]
    else:
        pairs = [((cx1, cy2), (ix1, iy2)), ((cx2, cy1), (ix2, iy1))]

    for (x_a, y_a), (x_b, y_b) in pairs:
        ax.plot(
            [x_a, x_b],
            [y_a, y_b],
            color="white",
            linewidth=1.2,
            alpha=0.72,
            zorder=4.0,
        )
        ax.plot(
            [x_a, x_b],
            [y_a, y_b],
            color="#222222",
            linewidth=0.65,
            linestyle=":",
            alpha=0.88,
            zorder=4.1,
        )


def _build_label_items(panel: dict[str, Any]) -> list[dict[str, Any]]:
    """Return label items sorted by priority: TP (desc score) -> FP (desc score) -> FN."""
    items: list[dict[str, Any]] = []
    tp_pairs = sorted(
        zip(panel["tp_boxes"], panel["tp_scores"]),
        key=lambda pair: -float(pair[1]),
    )
    for box, score in tp_pairs:
        items.append({"box": box, "text": f"TP {score:.2f}", "color": COLOR_TP})

    fp_pairs = sorted(
        zip(panel["fp_boxes"], panel["fp_scores"]),
        key=lambda pair: -float(pair[1]),
    )
    for box, score in fp_pairs:
        items.append({"box": box, "text": f"FP {score:.2f}", "color": COLOR_FP})

    for box in panel["fn_boxes"]:
        items.append({"box": box, "text": "FN", "color": COLOR_FN})

    return items


def _draw_panel_boxes(
    ax: plt.Axes,
    gt_boxes: np.ndarray,
    panel: dict[str, Any],
    *,
    lw_base: float,
    fn_pad: float,
) -> list[tuple[float, float, float, float]]:
    """Draw all GT/FN/TP/FP boxes before labels and return their data-coordinate rects."""
    box_rects: list[tuple[float, float, float, float]] = []

    for gt_box in gt_boxes:
        _draw_box_rect(
            ax,
            gt_box,
            edgecolor=COLOR_GT,
            linestyle="-",
            linewidth=lw_base,
            zorder=3.0,
        )
        box_rects.append((float(gt_box[0]), float(gt_box[1]), float(gt_box[2]), float(gt_box[3])))

    for fn_box in panel["fn_boxes"]:
        _draw_box_rect(
            ax,
            fn_box,
            edgecolor=COLOR_FN,
            linestyle="-.",
            linewidth=lw_base + 0.3,
            pad=fn_pad,
            zorder=3.2,
        )
        box_rects.append(
            (
                float(fn_box[0]) - fn_pad,
                float(fn_box[1]) - fn_pad,
                float(fn_box[2]) + fn_pad,
                float(fn_box[3]) + fn_pad,
            )
        )

    for tp_box in panel["tp_boxes"]:
        _draw_box_rect(
            ax,
            tp_box,
            edgecolor=COLOR_TP,
            linestyle="-",
            linewidth=lw_base,
            zorder=3.4,
        )
        box_rects.append((float(tp_box[0]), float(tp_box[1]), float(tp_box[2]), float(tp_box[3])))

    for fp_box in panel["fp_boxes"]:
        _draw_box_rect(
            ax,
            fp_box,
            edgecolor=COLOR_FP,
            linestyle="--",
            linewidth=lw_base,
            zorder=3.6,
        )
        box_rects.append((float(fp_box[0]), float(fp_box[1]), float(fp_box[2]), float(fp_box[3])))

    return box_rects


def _save_sample_comparison_png(
    sample: dict[str, Any],
    run_panels: list[dict[str, Any]],
    out_path: Path,
    *,
    score_thresh: float,
    iou_thresh: float,
) -> None:
    """Render side-by-side GT/TP/FP/FN panels for one test-pack sample across runs."""
    with Image.open(sample["img_path"]) as pil_img:
        rgb_array = np.asarray(pil_img.convert("RGB"))

    orig_w = sample["orig_w"]
    orig_h = sample["orig_h"]
    gt_boxes = sample["gt_boxes"]
    n_runs = len(run_panels)

    # Compact aspect-aware figure layout (~10.2 x 3.1 in @ 220 dpi for 3 x 16:9 panels)
    fig_w = max(6.8, 3.4 * n_runs)
    wspace = 0.03
    left_margin = 0.01
    right_margin = 0.99
    usable_w = (right_margin - left_margin) * fig_w
    panel_w_in = usable_w / (n_runs + wspace * max(0, n_runs - 1))
    panel_h_in = panel_w_in * (float(orig_h) / max(float(orig_w), 1.0))
    top_pad_in = 0.80
    bottom_pad_in = 0.44
    fig_h = max(2.95, panel_h_in + top_pad_in + bottom_pad_in)

    inset_spec = _compute_zoom_inset_spec(gt_boxes, run_panels, orig_w, orig_h)

    fig = None
    try:
        fig, axes = plt.subplots(1, n_runs, figsize=(fig_w, fig_h), squeeze=False)
        ax_row = axes[0]

        for ax, panel in zip(ax_row, run_panels):
            ax.imshow(rgb_array)
            ax.set_xlim(0.0, float(orig_w))
            ax.set_ylim(float(orig_h), 0.0)
            ax.set_axis_off()

            # 1. Draw all rectangles before placing labels
            main_box_rects = _draw_panel_boxes(
                ax,
                gt_boxes,
                panel,
                lw_base=1.5 if inset_spec is None else 1.2,
                fn_pad=2.0,
            )
            label_items = _build_label_items(panel)

            avoid_main: list[tuple[float, float, float, float]] = []
            if inset_spec is not None:
                avoid_main.append(inset_spec["inset_data_rect"])
                avoid_main.append(inset_spec["crop_rect"])

            # Place main-panel labels when no zoomed inset is needed; when zoomed inset
            # is active, show crisp ROI + connectors on main frame and all labels inside inset
            # so tiny targets stay completely uncluttered in full view.
            if inset_spec is None:
                _place_non_overlapping_labels(
                    ax,
                    label_items,
                    xlim=(0.0, float(orig_w)),
                    ylim=(0.0, float(orig_h)),
                    ax_w_in=panel_w_in,
                    ax_h_in=panel_h_in,
                    fontsize=8.2,
                    box_rects=main_box_rects,
                    avoid_rects=avoid_main,
                )
            else:
                crop_rect = inset_spec["crop_rect"]
                cx1, cy1, cx2, cy2 = crop_rect
                inset_bounds = inset_spec["inset_bounds"]
                inset_data_rect = inset_spec["inset_data_rect"]
                zoom = inset_spec["zoom"]

                _draw_roi_and_connectors(ax, crop_rect, inset_data_rect)

                inset_ax = ax.inset_axes(inset_bounds)
                inset_ax.imshow(rgb_array)
                inset_ax.set_xlim(cx1, cx2)
                inset_ax.set_ylim(cy2, cy1)
                inset_ax.set_xticks([])
                inset_ax.set_yticks([])
                for spine in inset_ax.spines.values():
                    spine.set_edgecolor("white")
                    spine.set_linewidth(1.8)

                # Thin dark inner hairline for contrast on bright sky backgrounds
                inset_w = cx2 - cx1
                inset_h = cy2 - cy1
                _draw_box_rect(
                    inset_ax,
                    (cx1 + 0.005 * inset_w, cy1 + 0.005 * inset_h, cx2 - 0.005 * inset_w, cy2 - 0.005 * inset_h),
                    edgecolor="#1A1A1A",
                    linestyle="-",
                    linewidth=0.75,
                    zorder=8.0,
                )

                inset_box_rects = _draw_panel_boxes(
                    inset_ax,
                    gt_boxes,
                    panel,
                    lw_base=1.6,
                    fn_pad=0.9,
                )

                # Reserve bottom-left corner inside inset for the magnification badge
                badge_text = f"{zoom:.1f}x zoom"
                inset_w_in = panel_w_in * float(inset_bounds[2])
                inset_h_in = panel_h_in * float(inset_bounds[3])
                bw, bh = _estimate_label_footprint(
                    badge_text,
                    fontsize=7.2,
                    ax_w_in=inset_w_in,
                    ax_h_in=inset_h_in,
                    x_span=inset_w,
                    y_span=inset_h,
                )
                badge_rect = (
                    cx1 + 0.02 * inset_w,
                    cy2 - 0.03 * inset_h - bh,
                    cx1 + 0.02 * inset_w + bw,
                    cy2 - 0.03 * inset_h,
                )
                inset_ax.text(
                    cx1 + 0.03 * inset_w,
                    cy2 - 0.045 * inset_h,
                    badge_text,
                    color="white",
                    fontsize=7.2,
                    fontweight="bold",
                    ha="left",
                    va="bottom",
                    zorder=7.5,
                    bbox={
                        "facecolor": "#1A1A1A",
                        "alpha": 0.78,
                        "edgecolor": "white",
                        "linewidth": 0.4,
                        "boxstyle": "round,pad=0.16",
                    },
                )

                _place_non_overlapping_labels(
                    inset_ax,
                    label_items,
                    xlim=(cx1, cx2),
                    ylim=(cy1, cy2),
                    ax_w_in=inset_w_in,
                    ax_h_in=inset_h_in,
                    fontsize=7.6,
                    box_rects=inset_box_rects,
                    avoid_rects=[badge_rect],
                )

            ax.set_title(
                f"{panel['run_name']}\n"
                f"TP={panel['tp']}  FP={panel['fp']}  FN={panel['fn']}  (GT={panel['gt_count']})",
                fontsize=12.4,
                pad=4.0,
            )

        legend_handles = [
            Line2D([0], [0], color=COLOR_GT, lw=2.2, linestyle="-", label="GT (Ground Truth)"),
            Line2D([0], [0], color=COLOR_TP, lw=2.2, linestyle="-", label="TP (True Positive)"),
            Line2D([0], [0], color=COLOR_FP, lw=2.2, linestyle="--", label="FP (False Positive)"),
            Line2D([0], [0], color=COLOR_FN, lw=2.4, linestyle="-.", label="FN (Missed GT)"),
        ]
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            ncol=4,
            fontsize=11.6,
            frameon=True,
            bbox_to_anchor=(0.5, 0.015),
            handlelength=2.0,
            columnspacing=1.2,
        )
        fig.suptitle(
            f"Sample {sample['sample_id']} ({orig_w}x{orig_h}) | "
            f"score >= {score_thresh:.2f}, IoU >= {iou_thresh:.2f}",
            fontsize=13.6,
            fontweight="bold",
            y=0.985,
        )
        top_frac = max(0.68, 1.0 - top_pad_in / fig_h)
        bottom_frac = min(0.22, bottom_pad_in / fig_h)
        fig.subplots_adjust(
            top=top_frac,
            bottom=bottom_frac,
            left=left_margin,
            right=right_margin,
            wspace=wspace,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=220)
    finally:
        if fig is not None:
            plt.close(fig)


def run_test_pack_predictions(
    run_specs: Sequence[tuple[Path | str, Path | str]],
    test_pack_dir: Path | str,
    out_csv: Path | str,
    visuals_dir: Path | str,
    score_thresh: float = 0.50,
    iou_thresh: float = 0.50,
    device: str | torch.device = "auto",
    pretrained: bool = False,
) -> list[dict[str, Any]]:
    """Run one or more checkpoints on a small test pack, export CSV rows, and draw GT/TP/FP/FN overlays."""
    if not run_specs:
        raise ValueError("run_specs must contain at least one (config_path, checkpoint_path) pair")
    score_t, iou_t = _validate_thresholds(score_thresh, iou_thresh)
    resolved_device = device if isinstance(device, torch.device) else resolve_device(str(device))

    loaded_specs: list[tuple[ExperimentConfig, Path]] = []
    seen_runs: set[str] = set()
    for cfg_path, ckpt_path in run_specs:
        cfg = load_config(cfg_path)
        if cfg.run_name in seen_runs:
            raise ValueError(f"Duplicate run_name {cfg.run_name!r} in run_specs")
        seen_runs.add(cfg.run_name)
        loaded_specs.append((cfg, Path(ckpt_path)))

    validate_controlled_configs([cfg for cfg, _ in loaded_specs])

    samples = _load_test_pack_samples(Path(test_pack_dir))
    panels_by_sample: dict[str, list[dict[str, Any]]] = {s["sample_id"]: [] for s in samples}
    rows_by_sample: dict[str, list[dict[str, Any]]] = {s["sample_id"]: [] for s in samples}

    for cfg, ckpt_path in loaded_specs:
        model = build_model(cfg, pretrained=pretrained)
        state_dict, _ = load_checkpoint(
            ckpt_path,
            device=resolved_device,
            expected_run_name=cfg.run_name,
        )
        model.load_state_dict(state_dict)
        model.to(resolved_device)
        model.eval()

        with torch.no_grad():
            for sample in samples:
                with Image.open(sample["img_path"]) as pil_img:
                    rgb_img = pil_img.convert("RGB")
                img_tensor = F.to_tensor(rgb_img).to(resolved_device)
                outputs = model([img_tensor])
                out = outputs[0]

                pred_boxes_t = out["boxes"].detach().cpu()
                pred_scores_t = out["scores"].detach().cpu()
                if "labels" in out:
                    keep_uav = out["labels"].detach().cpu() == UAV_LABEL
                    pred_boxes_t = pred_boxes_t[keep_uav]
                    pred_scores_t = pred_scores_t[keep_uav]

                raw_boxes = pred_boxes_t.numpy().astype(np.float64, copy=False).reshape(-1, 4)
                raw_scores = pred_scores_t.numpy().astype(np.float64, copy=False).reshape(-1)
                gt_boxes = sample["gt_boxes"]

                counts = compute_fixed_threshold_counts(
                    [{"sample_id": sample["sample_id"], "boxes": raw_boxes, "scores": raw_scores}],
                    [{"sample_id": sample["sample_id"], "boxes": gt_boxes}],
                    score_thresh=score_t,
                    iou_thresh=iou_t,
                )
                img_res = counts["per_image"][0]

                kept_mask = raw_scores >= score_t
                kept_boxes = raw_boxes[kept_mask]
                kept_scores = raw_scores[kept_mask]
                if len(kept_scores) > 0:
                    order = np.argsort(-kept_scores, kind="mergesort")
                    kept_boxes = kept_boxes[order]
                    kept_scores = kept_scores[order]

                row: dict[str, Any] = {
                    "sample_id": sample["sample_id"],
                    "run_name": cfg.run_name,
                    "checkpoint_name": ckpt_path.name,
                    "orig_w": sample["orig_w"],
                    "orig_h": sample["orig_h"],
                    "gt_count": int(img_res["gt_count"]),
                    "gt_boxes": _round_boxes(gt_boxes),
                    "pred_count": int(img_res["pred_count"]),
                    "pred_boxes": _round_boxes(kept_boxes),
                    "pred_scores": _round_scores(kept_scores),
                    "tp": int(img_res["tp"]),
                    "fp": int(img_res["fp"]),
                    "fn": int(img_res["fn"]),
                }
                rows_by_sample[sample["sample_id"]].append(row)

                tp_indices = img_res["tp_pred_indices"]
                fp_indices = img_res["fp_pred_indices"]
                missed_gt_indices = img_res["missed_gt_indices"]
                panels_by_sample[sample["sample_id"]].append(
                    {
                        "run_name": cfg.run_name,
                        "gt_count": int(img_res["gt_count"]),
                        "tp": int(img_res["tp"]),
                        "fp": int(img_res["fp"]),
                        "fn": int(img_res["fn"]),
                        "tp_boxes": [raw_boxes[i].tolist() for i in tp_indices],
                        "tp_scores": [float(raw_scores[i]) for i in tp_indices],
                        "fp_boxes": [raw_boxes[i].tolist() for i in fp_indices],
                        "fp_scores": [float(raw_scores[i]) for i in fp_indices],
                        "fn_boxes": [gt_boxes[i].tolist() for i in missed_gt_indices],
                    }
                )

    ordered_rows: list[dict[str, Any]] = []
    out_vis_dir = Path(visuals_dir)
    out_vis_dir.mkdir(parents=True, exist_ok=True)

    for sample in samples:
        sid = sample["sample_id"]
        ordered_rows.extend(rows_by_sample[sid])
        _save_sample_comparison_png(
            sample,
            panels_by_sample[sid],
            out_vis_dir / f"{sid}_comparison.png",
            score_thresh=score_t,
            iou_thresh=iou_t,
        )

    out_csv_path = Path(out_csv)
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with out_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(PREDICTION_CSV_COLUMNS), lineterminator="\n")
        writer.writeheader()
        for row in ordered_rows:
            writer.writerow(
                {
                    "sample_id": row["sample_id"],
                    "run_name": row["run_name"],
                    "checkpoint_name": row["checkpoint_name"],
                    "orig_w": row["orig_w"],
                    "orig_h": row["orig_h"],
                    "gt_count": row["gt_count"],
                    "gt_boxes": json.dumps(row["gt_boxes"]),
                    "pred_count": row["pred_count"],
                    "pred_boxes": json.dumps(row["pred_boxes"]),
                    "pred_scores": json.dumps(row["pred_scores"]),
                    "tp": row["tp"],
                    "fp": row["fp"],
                    "fn": row["fn"],
                }
            )

    return ordered_rows


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ``python -m src.predict_pack``."""
    parser = argparse.ArgumentParser(
        description="Run Anti-UAV checkpoints on a small test pack and export CSV predictions + GT/TP/FP/FN panels."
    )
    parser.add_argument(
        "--run",
        action="append",
        nargs=2,
        metavar=("CONFIG", "CHECKPOINT"),
        default=None,
        help="Repeatable (config YAML, checkpoint .pt) pair to evaluate on the test pack.",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        type=Path,
        default=None,
        help="Alternative to --run: list of config YAML paths (paired 1-to-1 with --checkpoints).",
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        type=Path,
        default=None,
        help="Alternative to --run: list of checkpoint .pt paths (paired 1-to-1 with --configs).",
    )
    parser.add_argument(
        "--test-pack-dir",
        type=Path,
        required=True,
        help="Test-pack directory containing img/ and xml/ subdirectories.",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        required=True,
        help="Output CSV path for test-pack predictions.",
    )
    parser.add_argument(
        "--visuals-dir",
        type=Path,
        required=True,
        help="Output directory for <sample_id>_comparison.png overlays.",
    )
    parser.add_argument(
        "--score-thresh",
        type=float,
        default=0.50,
        help="Confidence score threshold for fixed-threshold TP/FP/FN matching (default: 0.50).",
    )
    parser.add_argument(
        "--iou-thresh",
        type=float,
        default=0.50,
        help="IoU threshold for TP/FP/FN matching (default: 0.50).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Inference device ('auto', 'cpu', 'cuda', ...).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for test-pack prediction CSV export and comparison visuals."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    run_specs: list[tuple[Path, Path]] = []
    if args.run is not None and (args.configs is not None or args.checkpoints is not None):
        parser.error("Use either --run CONFIG CHECKPOINT or --configs/--checkpoints, not both.")
    if args.run is not None:
        run_specs = [(Path(c), Path(k)) for c, k in args.run]
    elif args.configs is not None or args.checkpoints is not None:
        if args.configs is None or args.checkpoints is None:
            parser.error("--configs and --checkpoints must be provided together.")
        if len(args.configs) != len(args.checkpoints):
            parser.error(
                f"Mismatched lengths: {len(args.configs)} --configs vs {len(args.checkpoints)} --checkpoints."
            )
        run_specs = list(zip(args.configs, args.checkpoints))
    else:
        parser.error("Provide at least one run via --run CONFIG CHECKPOINT or --configs/--checkpoints.")

    rows = run_test_pack_predictions(
        run_specs=run_specs,
        test_pack_dir=args.test_pack_dir,
        out_csv=args.out_csv,
        visuals_dir=args.visuals_dir,
        score_thresh=args.score_thresh,
        iou_thresh=args.iou_thresh,
        device=args.device,
    )
    total_tp = sum(r["tp"] for r in rows)
    total_fp = sum(r["fp"] for r in rows)
    total_fn = sum(r["fn"] for r in rows)
    print(
        f"Test-pack prediction complete | rows={len(rows)} "
        f"(TP={total_tp} FP={total_fp} FN={total_fn}) | "
        f"csv={args.out_csv} | visuals={args.visuals_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
