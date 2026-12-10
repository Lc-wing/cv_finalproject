"""Log-based training loss and scale/latency comparison figure generator."""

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
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from src.eval import SCALE_BIN_NAMES

VALID_X_AXES: tuple[str, ...] = ("epoch", "step")

RUN_COLORS: dict[str, str] = {
    "res_800": "#1F77B4",
    "res_480": "#D62728",
    "res_480_small_anchor": "#2CA02C",
}
FALLBACK_COLORS: tuple[str, ...] = (
    "#1F77B4",
    "#D62728",
    "#2CA02C",
    "#9467BD",
    "#FF7F0E",
    "#17BECF",
)
SCALE_LABELS: dict[str, str] = {
    "tiny": "Tiny",
    "small": "Small",
    "medium_large": "Medium/Large",
}
EPOCH_SUBLOSS_COLUMNS: dict[str, str] = {
    "classifier": "train_loss_classifier",
    "box_reg": "train_loss_box_reg",
    "objectness": "train_loss_objectness",
    "rpn_box_reg": "train_loss_rpn_box_reg",
}
STEP_SUBLOSS_COLUMNS: dict[str, str] = {
    "classifier": "loss_classifier",
    "box_reg": "loss_box_reg",
    "objectness": "loss_objectness",
    "rpn_box_reg": "loss_rpn_box_reg",
}


def _color_for_run(run_name: str, index: int) -> str:
    if run_name in RUN_COLORS:
        return RUN_COLORS[run_name]
    return FALLBACK_COLORS[index % len(FALLBACK_COLORS)]


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _parse_finite_float(raw: str | None, field: str, path: Path, row_num: int) -> float:
    if raw is None or not raw.strip():
        raise ValueError(f"Missing '{field}' at row {row_num} in '{path.name}'")
    try:
        val = float(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"Non-numeric '{field}'={raw!r} at row {row_num} in '{path.name}'"
        ) from exc
    if not math.isfinite(val):
        raise ValueError(f"Non-finite '{field}'={raw!r} at row {row_num} in '{path.name}'")
    return val


def _expected_run_name_from_log_path(log_path: Path, x_axis: str) -> str:
    """Derive expected ``run_name`` prefix from a raw step or epoch CSV log filename."""
    stem = log_path.stem
    if x_axis == "epoch":
        if stem.endswith("_step_log"):
            raise ValueError(
                f"Log file '{log_path.name}' is a step log, incompatible with x_axis='epoch'"
            )
        expected = stem[: -len("_epoch_log")] if stem.endswith("_epoch_log") else stem
    elif x_axis == "step":
        if stem.endswith("_epoch_log"):
            raise ValueError(
                f"Log file '{log_path.name}' is an epoch log, incompatible with x_axis='step'"
            )
        expected = stem[: -len("_step_log")] if stem.endswith("_step_log") else stem
    else:
        raise ValueError(f"x_axis must be one of {VALID_X_AXES}, got {x_axis!r}")

    if not expected:
        raise ValueError(f"Could not derive a non-empty run_name prefix from '{log_path.name}'")
    return expected


def _read_training_log(log_path: Path, x_axis: str) -> dict[str, Any]:
    """Read and validate a raw epoch or step CSV log produced by ``src.train``."""
    if not log_path.is_file():
        raise FileNotFoundError(f"Training log CSV not found: {log_path}")

    expected_run_name = _expected_run_name_from_log_path(log_path, x_axis)
    x_col = "epoch" if x_axis == "epoch" else "global_step"
    y_col = "train_total_loss" if x_axis == "epoch" else "total_loss"
    required_cols = ("run_name", x_col, y_col)
    subloss_cols = EPOCH_SUBLOSS_COLUMNS if x_axis == "epoch" else STEP_SUBLOSS_COLUMNS

    with log_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"Training log CSV '{log_path.name}' is empty (missing header)")
        missing = [c for c in required_cols if c not in reader.fieldnames]
        if missing:
            raise ValueError(
                f"Training log CSV '{log_path.name}' missing required columns {missing} "
                f"for x_axis={x_axis!r}; found {reader.fieldnames}"
            )

        has_val_ap50 = x_axis == "epoch" and "val_ap50" in reader.fieldnames
        has_sublosses = all(col in reader.fieldnames for col in subloss_cols.values())
        xs: list[float] = []
        ys: list[float] = []
        val_ap50s: list[float] = []
        sublosses: dict[str, list[float]] = {k: [] for k in subloss_cols}

        for row_num, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(
                    f"Malformed CSV row {row_num} with extra columns in '{log_path.name}'"
                )
            row_run_name = (row.get("run_name") or "").strip()
            if not row_run_name or row_run_name != expected_run_name:
                raise ValueError(
                    f"CSV log '{log_path.name}' row {row_num} has run_name={row_run_name!r}, "
                    f"which does not match filename prefix {expected_run_name!r}"
                )
            xs.append(_parse_finite_float(row.get(x_col), x_col, log_path, row_num))
            ys.append(_parse_finite_float(row.get(y_col), y_col, log_path, row_num))
            if has_val_ap50:
                raw_ap = row.get("val_ap50")
                if raw_ap is None or not raw_ap.strip():
                    has_val_ap50 = False
                else:
                    val_ap50s.append(_parse_finite_float(raw_ap, "val_ap50", log_path, row_num))
            if has_sublosses:
                for key, col_name in subloss_cols.items():
                    raw_sub = row.get(col_name)
                    if raw_sub is None or not raw_sub.strip():
                        has_sublosses = False
                        break
                    sublosses[key].append(
                        _parse_finite_float(raw_sub, col_name, log_path, row_num)
                    )

    if not xs:
        raise ValueError(f"Training log CSV '{log_path.name}' contains no data rows")

    entry: dict[str, Any] = {
        "run_name": expected_run_name,
        "log_file": log_path.name,
        "log_path": str(log_path),
        "x_axis": x_axis,
        "num_points": len(xs),
        "x_values": xs,
        "loss_values": ys,
        "initial_loss": ys[0],
        "final_loss": ys[-1],
        "min_loss": min(ys),
    }
    if has_val_ap50 and len(val_ap50s) == len(xs):
        entry["val_ap50_values"] = val_ap50s
        entry["best_val_ap50"] = max(val_ap50s)
        entry["final_val_ap50"] = val_ap50s[-1]
    if has_sublosses and all(len(vals) == len(xs) for vals in sublosses.values()):
        entry["component_losses"] = sublosses
    return entry


def plot_training_loss(
    log_paths: Sequence[Path | str],
    out_path: Path | str,
    x_axis: str = "epoch",
) -> dict[str, dict[str, Any]]:
    """Regenerate training loss curves directly from raw CSV logs and write a PNG figure.

    Verifies that every row's ``run_name`` matches its raw CSV filename prefix
    (e.g., ``res_800`` matches ``res_800_epoch_log.csv`` or ``res_800_step_log.csv``).
    When epoch logs include both ``val_ap50`` and all four Faster R-CNN sub-loss
    columns, renders a 2x2 decomposed figure (Total Loss, Validation AP50 with
    best-epoch markers, RPN losses, and RoI head losses). Falls back cleanly to
    1x2 or 1x1 layouts for minimal or step-level CSV logs.
    """
    if x_axis not in VALID_X_AXES:
        raise ValueError(f"x_axis must be one of {VALID_X_AXES}, got {x_axis!r}")
    if not log_paths:
        raise ValueError("log_paths must contain at least one raw CSV log path")

    parsed: list[dict[str, Any]] = []
    seen_runs: set[str] = set()
    for raw_path in log_paths:
        entry = _read_training_log(Path(raw_path), x_axis=x_axis)
        run_name = entry["run_name"]
        if run_name in seen_runs:
            raise ValueError(f"Duplicate run_name {run_name!r} across log_paths")
        seen_runs.add(run_name)
        parsed.append(entry)

    plot_val_ap = x_axis == "epoch" and all("val_ap50_values" in e for e in parsed)
    plot_decomposed = plot_val_ap and all("component_losses" in e for e in parsed)
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig = None
    try:
        x_label = "Epoch" if x_axis == "epoch" else "Global Step"
        marker = "o" if x_axis == "epoch" else None

        if plot_decomposed:
            fig, axes = plt.subplots(2, 2, figsize=(9.8, 7.2))
            ax_loss, ax_ap = axes[0, 0], axes[0, 1]
            ax_rpn, ax_roi = axes[1, 0], axes[1, 1]

            run_handles: list[Line2D] = []
            for idx, entry in enumerate(parsed):
                run_name = entry["run_name"]
                color = _color_for_run(run_name, idx)
                xs = entry["x_values"]
                comp = entry["component_losses"]

                ax_loss.plot(
                    xs,
                    entry["loss_values"],
                    label=run_name,
                    color=color,
                    linewidth=2.0,
                    marker="o",
                    markersize=4.5,
                )

                val_aps = entry["val_ap50_values"]
                ax_ap.plot(
                    xs,
                    val_aps,
                    label=run_name,
                    color=color,
                    linewidth=2.0,
                    marker="o",
                    markersize=4.5,
                )
                best_idx = int(np.argmax(val_aps))
                ax_ap.scatter(
                    [xs[best_idx]],
                    [val_aps[best_idx]],
                    marker="*",
                    s=125,
                    color=color,
                    edgecolors="#1A1A1A",
                    linewidths=0.75,
                    zorder=6,
                )

                # Bottom-left: RPN losses (objectness solid circle, rpn_box_reg dashed triangle)
                ax_rpn.plot(
                    xs,
                    comp["objectness"],
                    color=color,
                    linewidth=1.9,
                    linestyle="-",
                    marker="o",
                    markersize=4.0,
                )
                ax_rpn.plot(
                    xs,
                    comp["rpn_box_reg"],
                    color=color,
                    linewidth=1.55,
                    linestyle="--",
                    marker="^",
                    markersize=4.0,
                    alpha=0.88,
                )

                # Bottom-right: RoI head losses (box_reg solid circle, classifier dashed square)
                ax_roi.plot(
                    xs,
                    comp["box_reg"],
                    color=color,
                    linewidth=1.9,
                    linestyle="-",
                    marker="o",
                    markersize=4.0,
                )
                ax_roi.plot(
                    xs,
                    comp["classifier"],
                    color=color,
                    linewidth=1.55,
                    linestyle="--",
                    marker="s",
                    markersize=3.8,
                    alpha=0.88,
                )

                run_handles.append(
                    Line2D([0], [0], color=color, lw=2.2, marker="o", markersize=5.0, label=run_name)
                )

            run_handles.append(
                Line2D(
                    [0],
                    [0],
                    color="none",
                    marker="*",
                    markersize=9.5,
                    markerfacecolor="#555555",
                    markeredgecolor="#1A1A1A",
                    label="Best Val AP50",
                )
            )

            ax_loss.set_title("(a) Training Total Loss vs. Epoch", fontsize=11.2, fontweight="bold")
            ax_loss.set_xlabel("Epoch", fontsize=10.2)
            ax_loss.set_ylabel("Total Loss", fontsize=10.2)

            ax_ap.set_title("(b) Validation AP50 vs. Epoch", fontsize=11.2, fontweight="bold")
            ax_ap.set_xlabel("Epoch", fontsize=10.2)
            ax_ap.set_ylabel("Validation AP50", fontsize=10.2)
            ax_ap.set_ylim(0.0, 1.03)

            ax_rpn.set_title("(c) RPN Losses: objectness & rpn_box_reg", fontsize=11.2, fontweight="bold")
            ax_rpn.set_xlabel("Epoch", fontsize=10.2)
            ax_rpn.set_ylabel("RPN Loss", fontsize=10.2)
            ax_rpn.legend(
                handles=[
                    Line2D([0], [0], color="#333333", lw=1.9, ls="-", marker="o", ms=4.2, label="objectness"),
                    Line2D([0], [0], color="#333333", lw=1.6, ls="--", marker="^", ms=4.2, label="rpn_box_reg"),
                ],
                loc="upper right",
                fontsize=9.2,
                frameon=True,
            )

            ax_roi.set_title("(d) RoI Head Losses: box_reg & classifier", fontsize=11.2, fontweight="bold")
            ax_roi.set_xlabel("Epoch", fontsize=10.2)
            ax_roi.set_ylabel("RoI Head Loss", fontsize=10.2)
            ax_roi.legend(
                handles=[
                    Line2D([0], [0], color="#333333", lw=1.9, ls="-", marker="o", ms=4.2, label="box_reg"),
                    Line2D([0], [0], color="#333333", lw=1.6, ls="--", marker="s", ms=4.0, label="classifier"),
                ],
                loc="upper left",
                fontsize=9.2,
                frameon=True,
            )

            for panel_ax in (ax_loss, ax_ap, ax_rpn, ax_roi):
                panel_ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                panel_ax.tick_params(labelsize=9.4)
                panel_ax.grid(True, linestyle="--", alpha=0.38)

            fig.suptitle(
                "Anti-UAV Training Dynamics: Decomposed Losses and Validation AP50",
                fontsize=13.0,
                fontweight="bold",
                y=0.98,
            )
            fig.legend(
                handles=run_handles,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.935),
                ncol=min(len(run_handles), 4),
                fontsize=9.8,
                frameon=True,
                columnspacing=1.3,
            )
            source_caption = "Source logs: " + ", ".join(e["log_file"] for e in parsed)
            fig.text(0.5, 0.015, source_caption, ha="center", va="bottom", fontsize=8.6, color="#444444")
            fig.subplots_adjust(top=0.84, bottom=0.10, left=0.08, right=0.975, hspace=0.36, wspace=0.24)
            fig.savefig(out_file, dpi=200)
        else:
            if plot_val_ap:
                fig, (ax_loss, ax_ap) = plt.subplots(1, 2, figsize=(9.8, 4.6))
            else:
                fig, ax_loss = plt.subplots(1, 1, figsize=(8.6, 4.6))
                ax_ap = None

            for idx, entry in enumerate(parsed):
                run_name = entry["run_name"]
                color = _color_for_run(run_name, idx)
                ax_loss.plot(
                    entry["x_values"],
                    entry["loss_values"],
                    label=run_name,
                    color=color,
                    linewidth=2.0,
                    marker=marker,
                    markersize=4.5 if marker else None,
                )
                if ax_ap is not None:
                    val_aps = entry["val_ap50_values"]
                    ax_ap.plot(
                        entry["x_values"],
                        val_aps,
                        label=run_name,
                        color=color,
                        linewidth=2.0,
                        marker="o",
                        markersize=4.5,
                    )
                    best_idx = int(np.argmax(val_aps))
                    ax_ap.scatter(
                        [entry["x_values"][best_idx]],
                        [val_aps[best_idx]],
                        marker="*",
                        s=120,
                        color=color,
                        edgecolors="#1A1A1A",
                        linewidths=0.75,
                        zorder=6,
                    )

            ax_loss.set_xlabel(x_label, fontsize=10.2)
            ax_loss.set_ylabel("Training Total Loss", fontsize=10.2)
            ax_loss.set_title(f"Training Total Loss vs. {x_label}", fontsize=11.4, fontweight="bold")
            if x_axis == "epoch":
                ax_loss.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax_loss.tick_params(labelsize=9.4)
            ax_loss.grid(True, linestyle="--", alpha=0.4)
            ax_loss.legend(loc="best", fontsize=9.4, frameon=True)

            if ax_ap is not None:
                ax_ap.set_xlabel("Epoch", fontsize=10.2)
                ax_ap.set_ylabel("Validation AP50", fontsize=10.2)
                ax_ap.set_title("Validation AP50 vs. Epoch", fontsize=11.4, fontweight="bold")
                ax_ap.xaxis.set_major_locator(MaxNLocator(integer=True))
                ax_ap.set_ylim(0.0, 1.03)
                ax_ap.tick_params(labelsize=9.4)
                ax_ap.grid(True, linestyle="--", alpha=0.4)
                ax_ap.legend(loc="best", fontsize=9.4, frameon=True)
                suptitle = "Anti-UAV Training Loss and Validation AP50"
                fig.subplots_adjust(top=0.84, bottom=0.17, left=0.08, right=0.97, wspace=0.25)
            else:
                suptitle = f"Anti-UAV Training Loss vs. {x_label}"
                fig.subplots_adjust(top=0.84, bottom=0.17, left=0.10, right=0.96)

            fig.suptitle(suptitle, fontsize=12.8, fontweight="bold")
            source_caption = "Source logs: " + ", ".join(e["log_file"] for e in parsed)
            fig.text(0.5, 0.03, source_caption, ha="center", va="bottom", fontsize=8.6, color="#444444")
            fig.savefig(out_file, dpi=200)
    finally:
        if fig is not None:
            plt.close(fig)

    return {entry["run_name"]: entry for entry in parsed}


def _read_eval_json(eval_path: Path) -> dict[str, Any]:
    """Load and validate an evaluation JSON produced by ``src.eval``."""
    if not eval_path.is_file():
        raise FileNotFoundError(f"Evaluation JSON not found: {eval_path}")

    with eval_path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)

    if not isinstance(payload, dict):
        raise ValueError(f"Evaluation JSON '{eval_path.name}' must be a JSON object")

    run_name = payload.get("run_name")
    if not isinstance(run_name, str) or not run_name.strip():
        raise ValueError(f"Evaluation JSON '{eval_path.name}' missing non-empty 'run_name'")
    run_name = run_name.strip()

    ap50 = payload.get("ap50")
    if not _is_strict_number(ap50) or not math.isfinite(float(ap50)):
        raise ValueError(f"Evaluation JSON '{eval_path.name}' has invalid 'ap50': {ap50!r}")

    by_scale = payload.get("by_scale")
    if not isinstance(by_scale, dict):
        raise ValueError(
            f"Evaluation JSON '{eval_path.name}' missing 'by_scale' dict required for scale plot"
        )
    scale_data: dict[str, dict[str, float | int]] = {}
    for bin_name in SCALE_BIN_NAMES:
        bin_info = by_scale.get(bin_name)
        if not isinstance(bin_info, dict):
            raise ValueError(
                f"Evaluation JSON '{eval_path.name}' missing by_scale[{bin_name!r}]"
            )
        recall = bin_info.get("recall")
        gt_count = bin_info.get("gt_count")
        tp = bin_info.get("tp")
        fn = bin_info.get("fn")
        if not _is_strict_number(recall) or not math.isfinite(float(recall)):
            raise ValueError(
                f"Evaluation JSON '{eval_path.name}' has invalid recall in '{bin_name}': {recall!r}"
            )
        if (
            not _is_strict_int(gt_count)
            or not _is_strict_int(tp)
            or not _is_strict_int(fn)
            or gt_count < 0
            or tp < 0
            or fn < 0
        ):
            raise ValueError(
                f"Evaluation JSON '{eval_path.name}' has invalid counts in '{bin_name}': "
                f"tp={tp!r}, fn={fn!r}, gt_count={gt_count!r}"
            )
        scale_data[bin_name] = {
            "recall": float(recall),
            "gt_count": int(gt_count),
            "tp": int(tp),
            "fn": int(fn),
        }

    latency = payload.get("latency")
    if not isinstance(latency, dict):
        raise ValueError(f"Evaluation JSON '{eval_path.name}' missing 'latency' dict")
    mean_ms = latency.get("mean_ms")
    fps = latency.get("fps")
    if (
        not _is_strict_number(mean_ms)
        or not math.isfinite(float(mean_ms))
        or float(mean_ms) < 0.0
        or not _is_strict_number(fps)
        or not math.isfinite(float(fps))
        or float(fps) < 0.0
    ):
        raise ValueError(
            f"Evaluation JSON '{eval_path.name}' has invalid latency metrics: "
            f"mean_ms={mean_ms!r}, fps={fps!r}"
        )

    return {
        "run_name": run_name,
        "json_file": eval_path.name,
        "ap50": float(ap50),
        "by_scale": scale_data,
        "mean_ms": float(mean_ms),
        "fps": float(fps),
    }


def plot_scale_and_latency(
    eval_json_paths: Sequence[Path | str],
    out_path: Path | str,
) -> None:
    """Plot a 2-panel scale-stratified recall and inference latency comparison figure."""
    if not eval_json_paths:
        raise ValueError("eval_json_paths must contain at least one evaluation JSON path")

    records: list[dict[str, Any]] = []
    seen_runs: set[str] = set()
    for raw_path in eval_json_paths:
        rec = _read_eval_json(Path(raw_path))
        if rec["run_name"] in seen_runs:
            raise ValueError(f"Duplicate run_name {rec['run_name']!r} across eval_json_paths")
        seen_runs.add(rec["run_name"])
        records.append(rec)

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    n_runs = len(records)
    x_bins = np.arange(len(SCALE_BIN_NAMES), dtype=np.float64) * 2.38
    bar_width = min(0.74, 2.22 / float(n_runs))

    legend_cols = min(n_runs, 3)
    legend_rows = max(1, math.ceil(n_runs / legend_cols))
    title_pad = 30 + 14 * (legend_rows - 1)
    top_margin = max(0.68, 0.76 - 0.04 * (legend_rows - 1))

    fig = None
    try:
        fig, (ax_scale, ax_lat) = plt.subplots(
            1,
            2,
            figsize=(10.5, 4.75),
            gridspec_kw={"width_ratios": [1.82, 1.00]},
        )

        # Left panel: grouped scale-stratified recall bars with exact tp/gt_count annotations
        for idx, rec in enumerate(records):
            offset = (idx - (n_runs - 1) / 2.0) * bar_width
            recalls_pct = [rec["by_scale"][b]["recall"] * 100.0 for b in SCALE_BIN_NAMES]
            color = _color_for_run(rec["run_name"], idx)
            bars = ax_scale.bar(
                x_bins + offset,
                recalls_pct,
                width=bar_width * 0.66,
                label=rec["run_name"],
                color=color,
                edgecolor="#222222",
                linewidth=0.6,
            )
            for bar, bin_name in zip(bars, SCALE_BIN_NAMES):
                info = rec["by_scale"][bin_name]
                val_pct = info["recall"] * 100.0
                ax_scale.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val_pct + 2.0,
                    f"{val_pct:.1f}%\n{info['tp']}/{info['gt_count']}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                )

        ax_scale.set_xticks(x_bins)
        ax_scale.set_xticklabels([SCALE_LABELS[b] for b in SCALE_BIN_NAMES], fontsize=10.2)
        ax_scale.set_xlim(x_bins[0] - 1.18, x_bins[-1] + 1.18)
        ax_scale.set_ylabel("Recall (%)", fontsize=10.6)
        ax_scale.set_ylim(0.0, 124.0)
        ax_scale.tick_params(axis="y", labelsize=9.8)
        ax_scale.set_title("Recall by Original-Coordinate Target Scale", fontsize=11.0, fontweight="bold", pad=title_pad)
        ax_scale.grid(axis="y", linestyle="--", alpha=0.4)
        ax_scale.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=legend_cols,
            fontsize=9.4,
            frameon=True,
        )

        # Right panel: single-image latency (ms) with FPS and overall AP50 annotations
        x_runs = np.arange(n_runs, dtype=np.float64) * 1.15
        lat_vals = [rec["mean_ms"] for rec in records]
        colors = [_color_for_run(rec["run_name"], idx) for idx, rec in enumerate(records)]
        lat_bars = ax_lat.bar(
            x_runs,
            lat_vals,
            width=0.56,
            color=colors,
            edgecolor="#222222",
            linewidth=0.6,
        )
        max_ms = max(lat_vals) if lat_vals else 0.0
        y_headroom = max(max_ms * 1.50, 1.0)
        text_offset = y_headroom * 0.025
        for bar, rec in zip(lat_bars, records):
            ax_lat.text(
                bar.get_x() + bar.get_width() / 2.0,
                rec["mean_ms"] + text_offset,
                f"{rec['mean_ms']:.2f} ms\n{rec['fps']:.1f} FPS\nAP50 {rec['ap50'] * 100.0:.2f}%",
                ha="center",
                va="bottom",
                fontsize=8.3,
            )

        ax_lat.set_xticks(x_runs)
        ax_lat.set_xticklabels(
            [rec["run_name"] for rec in records],
            rotation=14 if n_runs > 2 else 0,
            ha="right" if n_runs > 2 else "center",
            fontsize=9.0,
        )
        ax_lat.set_xlim(x_runs[0] - 0.72, x_runs[-1] + 0.72)
        ax_lat.set_ylabel("Mean Latency (ms / image)", fontsize=10.6)
        ax_lat.set_ylim(0.0, y_headroom)
        ax_lat.tick_params(axis="y", labelsize=9.8)
        ax_lat.set_title("Latency, Speed & Overall AP50", fontsize=11.0, fontweight="bold", pad=title_pad)
        ax_lat.grid(axis="y", linestyle="--", alpha=0.4)

        fig.suptitle(
            "Anti-UAV Scale-Stratified Recall & Inference Speed Comparison",
            fontsize=12.6,
            fontweight="bold",
            y=0.97,
        )
        source_caption = "Source eval JSONs: " + ", ".join(rec["json_file"] for rec in records)
        fig.text(0.5, 0.018, source_caption, ha="center", va="bottom", fontsize=8.8, color="#444444")
        fig.subplots_adjust(top=top_margin, bottom=0.21, left=0.065, right=0.985, wspace=0.21)
        fig.savefig(out_file, dpi=200)
    finally:
        if fig is not None:
            plt.close(fig)


def plot_stride32_schematic(out_path: Path | str) -> Path:
    """Render a 2-panel schematic of finest-FPN stride-32 anchor geometry and 1080p grid density.

    Panel (a) illustrates four adjacent stride-32 anchor centers on the padded 800x480 input
    of ``res_480_small_anchor``, with exact 16 px cell anchors (22x12, 16x16, 12x22 px) and
    the downsampled sample ``00554`` UAV (13.8x6.3 px) centered at (16, 16), which yields
    exact IoU = 0.00 against all 16 px anchors at all four centers.

    Panel (b) compares effective finest-FPN anchor-center spacing projected back to original
    1920x1080 coordinates: ``res_800`` (46.1x46.1 px, 2.77x higher density) vs. ``res_480``
    (76.8x76.8 px) over the original 33x15 px ``00554`` UAV box.
    """
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig = None
    try:
        fig, (ax_a, ax_b) = plt.subplots(
            1,
            2,
            figsize=(9.8, 5.15),
            gridspec_kw={"width_ratios": [1.0, 1.0]},
        )

        # --- Panel (a): Stride-32 blind spot in resized 800x450 / padded 800x480 coords ---
        centers = [(0.0, 0.0), (32.0, 0.0), (0.0, 32.0), (32.0, 32.0)]
        # Exact TorchVision AnchorGenerator((16,), (0.5, 1.0, 2.0)) dimensions
        anchor_specs = [
            (22.0, 12.0, "-", 1.35),
            (16.0, 16.0, "--", 1.15),
            (12.0, 22.0, ":", 1.35),
        ]

        # Highlight the central uncovered blind zone between adjacent 16 px anchor envelopes
        blind_zone = patches.Rectangle(
            (11.0, 11.0),
            10.0,
            10.0,
            facecolor="#FFE0B2",
            edgecolor="#FB8C00",
            linestyle="--",
            linewidth=1.0,
            alpha=0.55,
            zorder=1.5,
        )
        ax_a.add_patch(blind_zone)

        # Stride-32 cell boundary
        ax_a.add_patch(
            patches.Rectangle(
                (0.0, 0.0),
                32.0,
                32.0,
                facecolor="none",
                edgecolor="#666666",
                linestyle="-.",
                linewidth=0.95,
                zorder=2.0,
            )
        )

        for cx, cy in centers:
            for aw, ah, ls, lw in anchor_specs:
                ax_a.add_patch(
                    patches.Rectangle(
                        (cx - aw / 2.0, cy - ah / 2.0),
                        aw,
                        ah,
                        facecolor=RUN_COLORS["res_480_small_anchor"],
                        alpha=0.07,
                        edgecolor="none",
                        zorder=2.2,
                    )
                )
                ax_a.add_patch(
                    patches.Rectangle(
                        (cx - aw / 2.0, cy - ah / 2.0),
                        aw,
                        ah,
                        facecolor="none",
                        edgecolor=RUN_COLORS["res_480_small_anchor"],
                        linestyle=ls,
                        linewidth=lw,
                        alpha=0.90,
                        zorder=2.5,
                    )
                )
            ax_a.scatter(
                [cx],
                [cy],
                color="#1A1A1A",
                s=34,
                zorder=5.0,
            )

        # Downsampled 00554 UAV (33x15 px at 1080p -> 13.75x6.25 px at 800x450) at midpoint (16, 16)
        uav_w, uav_h = 33.0 * (800.0 / 1920.0), 15.0 * (450.0 / 1080.0)
        uav_x1, uav_y1 = 16.0 - uav_w / 2.0, 16.0 - uav_h / 2.0
        ax_a.add_patch(
            patches.Rectangle(
                (uav_x1, uav_y1),
                uav_w,
                uav_h,
                facecolor=RUN_COLORS["res_480"],
                alpha=0.45,
                edgecolor="#8E0000",
                linewidth=1.8,
                zorder=6.0,
            )
        )

        # Stride dimension callout along top
        ax_a.annotate(
            "",
            xy=(0.0, -14.0),
            xytext=(32.0, -14.0),
            arrowprops={"arrowstyle": "<->", "color": "#222222", "lw": 1.2},
            zorder=7.0,
        )
        ax_a.text(
            16.0,
            -15.6,
            "Finest FPN stride = 32 px",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color="#222222",
        )

        # Callout for zero-IoU target cleanly inside bottom margin of panel (a)
        ax_a.annotate(
            "00554 UAV (13.8×6.3 px) at (16, 16)\nIoU = 0.00 with all 16 px anchors",
            xy=(16.0, 19.3),
            xytext=(16.0, 47.0),
            ha="center",
            va="top",
            fontsize=8.1,
            fontweight="bold",
            color="#8E0000",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFF3F3", "edgecolor": "#D62728", "lw": 0.9},
            arrowprops={"arrowstyle": "->", "color": "#8E0000", "lw": 1.1},
            zorder=8.0,
        )

        ax_a.set_xlim(-25.0, 57.0)
        ax_a.set_ylim(67.0, -23.0)
        ax_a.set_aspect("equal")
        ax_a.set_xlabel("Resized x coordinate (px)", fontsize=9.8)
        ax_a.set_ylabel("Resized y coordinate (px)", fontsize=9.8)
        ax_a.set_title("(a) Stride-32 Grid & 16 px Anchors (800×480)", fontsize=10.5, fontweight="bold")
        ax_a.tick_params(labelsize=8.8)
        ax_a.grid(True, linestyle=":", alpha=0.28)
        ax_a.legend(
            handles=[
                Line2D([0], [0], color=RUN_COLORS["res_480_small_anchor"], lw=1.5, ls="-", label="16 px anchors (22×12, 16×16, 12×22)"),
                patches.Patch(facecolor="#FFE0B2", edgecolor="#FB8C00", ls="--", label="Uncovered 10×10 px core"),
                Line2D([0], [0], color="#1A1A1A", marker="o", ls="none", ms=5.0, label="Stride-32 anchor centers"),
            ],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.17),
            fontsize=8.5,
            frameon=True,
            ncol=1,
        )

        # --- Panel (b): Effective 1080p anchor-center density (res_800 vs. res_480) ---
        stride_800_x, stride_800_y = 46.09, 46.14
        stride_480 = 76.80

        xs_800 = [0.0, stride_800_x, 2.0 * stride_800_x]
        ys_800 = [0.0, stride_800_y, 2.0 * stride_800_y]
        xs_480 = [0.0, stride_480]
        ys_480 = [0.0, stride_480]

        for x in xs_800:
            ax_b.axvline(x, color=RUN_COLORS["res_800"], linestyle="--", linewidth=0.9, alpha=0.55, zorder=2.0)
        for y in ys_800:
            ax_b.axhline(y, color=RUN_COLORS["res_800"], linestyle="--", linewidth=0.9, alpha=0.55, zorder=2.0)
        for x in xs_480:
            ax_b.axvline(x, color=RUN_COLORS["res_480"], linestyle=":", linewidth=1.25, alpha=0.72, zorder=2.2)
        for y in ys_480:
            ax_b.axhline(y, color=RUN_COLORS["res_480"], linestyle=":", linewidth=1.25, alpha=0.72, zorder=2.2)

        pts_800_x, pts_800_y = np.meshgrid(xs_800, ys_800)
        ax_b.scatter(
            pts_800_x.ravel(),
            pts_800_y.ravel(),
            color=RUN_COLORS["res_800"],
            marker="o",
            s=46,
            edgecolors="white",
            linewidths=0.6,
            zorder=4.5,
            label="res_800 centers (46.1 px stride)",
        )
        pts_480_x, pts_480_y = np.meshgrid(xs_480, ys_480)
        ax_b.scatter(
            pts_480_x.ravel(),
            pts_480_y.ravel(),
            color=RUN_COLORS["res_480"],
            marker="s",
            s=52,
            edgecolors="white",
            linewidths=0.6,
            zorder=4.8,
            label="res_480 centers (76.8 px stride)",
        )

        # Original 1080p 00554 UAV (33x15 px) at res_480 cell midpoint (38.4, 38.4)
        orig_uav_w, orig_uav_h = 33.0, 15.0
        mid_480 = stride_480 / 2.0
        ax_b.add_patch(
            patches.Rectangle(
                (mid_480 - orig_uav_w / 2.0, mid_480 - orig_uav_h / 2.0),
                orig_uav_w,
                orig_uav_h,
                facecolor="#FFB300",
                alpha=0.55,
                edgecolor="#8D4E00",
                linewidth=1.8,
                zorder=6.0,
            )
        )
        ax_b.text(
            mid_480,
            mid_480 - orig_uav_h / 2.0 - 4.0,
            "00554 UAV (33×15 px)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#6D3B00",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FFF8E1", "edgecolor": "#FFB300", "lw": 0.7},
            zorder=7.0,
        )

        # Stride comparison brackets cleanly inside frame
        ax_b.annotate(
            "",
            xy=(0.0, -8.0),
            xytext=(stride_800_x, -8.0),
            arrowprops={"arrowstyle": "<->", "color": RUN_COLORS["res_800"], "lw": 1.3},
            zorder=7.0,
        )
        ax_b.text(
            stride_800_x / 2.0,
            -10.0,
            "46.1 px",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=RUN_COLORS["res_800"],
        )
        ax_b.annotate(
            "",
            xy=(0.0, 102.0),
            xytext=(stride_480, 102.0),
            arrowprops={"arrowstyle": "<->", "color": RUN_COLORS["res_480"], "lw": 1.3},
            zorder=7.0,
        )
        ax_b.text(
            stride_480 / 2.0,
            106.0,
            "76.8 px\n(2.77× lower area density)",
            ha="center",
            va="top",
            fontsize=8.4,
            fontweight="bold",
            color=RUN_COLORS["res_480"],
        )

        ax_b.set_xlim(-22.0, 114.0)
        ax_b.set_ylim(132.0, -24.0)
        ax_b.set_aspect("equal")
        ax_b.set_xlabel("Original 1080p x coordinate (px)", fontsize=9.8)
        ax_b.set_ylabel("Original 1080p y coordinate (px)", fontsize=9.8)
        ax_b.set_title("(b) Effective 1080p Anchor-Center Grid Density", fontsize=10.5, fontweight="bold")
        ax_b.tick_params(labelsize=8.8)
        ax_b.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.17),
            fontsize=8.5,
            frameon=True,
            ncol=1,
        )

        fig.suptitle(
            "Finest-FPN Stride-32 Spatial Quantization and Effective 1080p Anchor Density",
            fontsize=11.8,
            fontweight="bold",
            y=0.975,
        )
        fig.subplots_adjust(top=0.86, bottom=0.29, left=0.075, right=0.975, wspace=0.26)
        fig.savefig(out_file, dpi=220)
    finally:
        if fig is not None:
            plt.close(fig)

    return out_file


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ``python -m src.plot_curves``."""
    parser = argparse.ArgumentParser(
        description="Regenerate Anti-UAV training loss curves, scale/latency plots, and stride-32 schematic."
    )
    parser.add_argument(
        "--logs",
        nargs="+",
        type=Path,
        default=None,
        help="Raw *_epoch_log.csv or *_step_log.csv paths from src.train.",
    )
    parser.add_argument(
        "--loss-out",
        type=Path,
        default=None,
        help="Output PNG path for training loss curve.",
    )
    parser.add_argument(
        "--x-axis",
        choices=VALID_X_AXES,
        default="epoch",
        help="X-axis column mode for loss curve ('epoch' or 'step'; default: epoch).",
    )
    parser.add_argument(
        "--eval-jsons",
        nargs="+",
        type=Path,
        default=None,
        help="Evaluation JSON paths produced by src.eval.",
    )
    parser.add_argument(
        "--compare-out",
        type=Path,
        default=None,
        help="Output PNG path for scale-recall and latency comparison chart.",
    )
    parser.add_argument(
        "--stride-schematic-out",
        type=Path,
        default=None,
        help="Optional output PNG path for the finest-FPN stride-32 anchor geometry schematic.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for regenerating training curves and evaluation comparison figures."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    has_loss_req = args.logs is not None or args.loss_out is not None
    has_cmp_req = args.eval_jsons is not None or args.compare_out is not None
    has_schematic_req = args.stride_schematic_out is not None

    if not has_loss_req and not has_cmp_req and not has_schematic_req:
        parser.error(
            "Provide --logs with --loss-out, --eval-jsons with --compare-out, and/or --stride-schematic-out."
        )
    if (args.logs is None) != (args.loss_out is None):
        parser.error("--logs and --loss-out must be provided together.")
    if (args.eval_jsons is None) != (args.compare_out is None):
        parser.error("--eval-jsons and --compare-out must be provided together.")

    if args.logs is not None and args.loss_out is not None:
        summary = plot_training_loss(args.logs, args.loss_out, x_axis=args.x_axis)
        runs_desc = ", ".join(
            f"{name} (final_loss={info['final_loss']:.4f}, n={info['num_points']})"
            for name, info in summary.items()
        )
        print(f"Saved training loss plot ({args.x_axis}) -> {args.loss_out} | {runs_desc}")

    if args.eval_jsons is not None and args.compare_out is not None:
        plot_scale_and_latency(args.eval_jsons, args.compare_out)
        print(f"Saved scale & latency plot -> {args.compare_out}")

    if args.stride_schematic_out is not None:
        plot_stride32_schematic(args.stride_schematic_out)
        print(f"Saved stride-32 anchor schematic -> {args.stride_schematic_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
