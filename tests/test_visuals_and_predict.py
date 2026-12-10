"""Tests for log-based curve plotting, test-pack predictions, and single-image CLI."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image

from src.config import load_config
from src.model import build_model
from src.plot_curves import (
    main as plot_curves_main,
    plot_scale_and_latency,
    plot_training_loss,
)
from src.predict_pack import (
    PREDICTION_CSV_COLUMNS,
    main as predict_pack_main,
    run_test_pack_predictions,
)
from src.predict_single import main as predict_single_main, predict_single_image


class _StubDetector(torch.nn.Module):
    """Deterministic stub detector returning scripted boxes/scores in original coordinates."""

    def __init__(self, outputs_by_size: dict[tuple[int, int], dict[str, torch.Tensor]]) -> None:
        super().__init__()
        self._outputs_by_size = outputs_by_size
        self.register_buffer("_dummy", torch.zeros(1))

    def load_state_dict(self, state_dict: dict[str, Any], strict: bool = True, assign: bool = False) -> Any:
        return None

    def forward(self, images: list[torch.Tensor]) -> list[dict[str, torch.Tensor]]:
        results: list[dict[str, torch.Tensor]] = []
        for img in images:
            h, w = int(img.shape[-2]), int(img.shape[-1])
            tpl = self._outputs_by_size[(w, h)]
            results.append({k: v.to(img.device) for k, v in tpl.items()})
        return results


def test_plot_curves_from_raw_logs_and_eval_json(tmp_path: Path) -> None:
    log = tmp_path / "res_800_epoch_log.csv"
    log.write_text(
        "run_name,epoch,train_total_loss,train_loss_classifier,train_loss_box_reg,"
        "train_loss_objectness,train_loss_rpn_box_reg,val_ap50,val_precision,val_recall,epoch_seconds,lr\n"
        "res_800,1,0.85,0.2,0.3,0.2,0.15,0.40,0.5,0.4,10.0,0.0002\n"
        "res_800,2,0.42,0.1,0.15,0.1,0.07,0.65,0.7,0.6,10.0,0.0001\n",
        encoding="utf-8",
    )
    out_loss = tmp_path / "loss.png"
    summary = plot_training_loss([log], out_loss)
    assert out_loss.exists() and out_loss.stat().st_size > 1000
    assert "res_800" in summary
    assert summary["res_800"]["log_file"] == "res_800_epoch_log.csv"
    assert summary["res_800"]["num_points"] == 2
    assert summary["res_800"]["final_loss"] == pytest.approx(0.42)

    ev = tmp_path / "res_800_test.json"
    ev.write_text(
        json.dumps(
            {
                "run_name": "res_800",
                "ap50": 0.72,
                "by_scale": {
                    "tiny": {"recall": 0.55, "gt_count": 100, "tp": 55, "fn": 45},
                    "small": {"recall": 0.80, "gt_count": 100, "tp": 80, "fn": 20},
                    "medium_large": {"recall": 0.92, "gt_count": 100, "tp": 92, "fn": 8},
                },
                "latency": {"mean_ms": 28.5, "fps": 35.1},
            }
        ),
        encoding="utf-8",
    )
    out_cmp = tmp_path / "scale_latency.png"
    plot_scale_and_latency([ev], out_cmp)
    assert out_cmp.exists() and out_cmp.stat().st_size > 1000


def test_plot_training_loss_step_axis_multi_run_and_validation(tmp_path: Path) -> None:
    log_a = tmp_path / "res_800_step_log.csv"
    log_a.write_text(
        "run_name,epoch,step,global_step,lr,total_loss,loss_classifier,loss_box_reg,loss_objectness,loss_rpn_box_reg\n"
        "res_800,1,1,1,0.0001,1.20,0.4,0.4,0.2,0.2\n"
        "res_800,1,2,2,0.0002,0.75,0.2,0.25,0.15,0.15\n",
        encoding="utf-8",
    )
    log_b = tmp_path / "res_480_small_anchor_step_log.csv"
    log_b.write_text(
        "run_name,epoch,step,global_step,lr,total_loss,loss_classifier,loss_box_reg,loss_objectness,loss_rpn_box_reg\n"
        "res_480_small_anchor,1,1,1,0.0001,1.35,0.45,0.45,0.25,0.20\n"
        "res_480_small_anchor,1,2,2,0.0002,0.80,0.25,0.25,0.15,0.15\n",
        encoding="utf-8",
    )

    out_step = tmp_path / "step_loss.png"
    summary = plot_training_loss([log_a, log_b], out_step, x_axis="step")
    assert out_step.exists() and out_step.stat().st_size > 1000
    assert set(summary.keys()) == {"res_800", "res_480_small_anchor"}
    assert summary["res_480_small_anchor"]["x_axis"] == "step"
    assert summary["res_480_small_anchor"]["min_loss"] == pytest.approx(0.80)

    # Mismatch between filename prefix and CSV run_name must fail hard
    bad_log = tmp_path / "res_480_epoch_log.csv"
    bad_log.write_text(
        "run_name,epoch,train_total_loss\nres_800,1,0.5\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="run_name"):
        plot_training_loss([bad_log], tmp_path / "bad.png", x_axis="epoch")

    # Mixed run_name rows in the same CSV must fail hard
    mixed_log = tmp_path / "res_800_epoch_log.csv"
    mixed_log.write_text(
        "run_name,epoch,train_total_loss\nres_800,1,0.5\nres_480,2,0.4\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="run_name"):
        plot_training_loss([mixed_log], tmp_path / "mixed.png", x_axis="epoch")

    # Passing step log when x_axis='epoch' must fail hard
    with pytest.raises(ValueError):
        plot_training_loss([log_a], tmp_path / "wrong_axis.png", x_axis="epoch")

    # Invalid x_axis must fail hard
    with pytest.raises(ValueError, match="x_axis"):
        plot_training_loss([log_a], tmp_path / "bad_axis.png", x_axis="invalid")


def test_plot_curves_cli_multi_run(tmp_path: Path) -> None:
    logs: list[Path] = []
    evals: list[Path] = []
    for run_name, ap50, tiny_tp, mean_ms in [
        ("res_800", 0.78, 62, 34.0),
        ("res_480", 0.64, 38, 16.5),
        ("res_480_small_anchor", 0.73, 56, 17.2),
    ]:
        log_path = tmp_path / f"{run_name}_epoch_log.csv"
        log_path.write_text(
            "run_name,epoch,train_total_loss,train_loss_classifier,train_loss_box_reg,"
            "train_loss_objectness,train_loss_rpn_box_reg,val_ap50,val_precision,val_recall,epoch_seconds,lr\n"
            f"{run_name},1,0.90,0.25,0.30,0.20,0.15,{ap50 - 0.15:.2f},0.60,0.50,12.0,0.0002\n"
            f"{run_name},2,0.50,0.15,0.15,0.10,0.10,{ap50:.2f},0.75,0.70,12.0,0.0001\n",
            encoding="utf-8",
        )
        logs.append(log_path)

        ev_path = tmp_path / f"{run_name}_test.json"
        ev_path.write_text(
            json.dumps(
                {
                    "run_name": run_name,
                    "ap50": ap50,
                    "by_scale": {
                        "tiny": {"recall": tiny_tp / 100.0, "gt_count": 100, "tp": tiny_tp, "fn": 100 - tiny_tp},
                        "small": {"recall": 0.80, "gt_count": 100, "tp": 80, "fn": 20},
                        "medium_large": {"recall": 0.90, "gt_count": 100, "tp": 90, "fn": 10},
                    },
                    "latency": {"mean_ms": mean_ms, "fps": 1000.0 / mean_ms},
                }
            ),
            encoding="utf-8",
        )
        evals.append(ev_path)

    loss_out = tmp_path / "figs" / "loss.png"
    cmp_out = tmp_path / "figs" / "compare.png"
    rc = plot_curves_main(
        [
            "--logs",
            *(str(p) for p in logs),
            "--loss-out",
            str(loss_out),
            "--x-axis",
            "epoch",
            "--eval-jsons",
            *(str(p) for p in evals),
            "--compare-out",
            str(cmp_out),
        ]
    )
    assert rc == 0
    assert loss_out.exists() and loss_out.stat().st_size > 1000
    assert cmp_out.exists() and cmp_out.stat().st_size > 1000


def test_plot_scale_and_latency_high_tiny_recall_legend_above_axes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import matplotlib.axes

    evals: list[Path] = []
    for run_name, ap50, tiny_recall, mean_ms in [
        ("res_800", 0.96, 0.95, 32.0),
        ("res_480", 0.93, 0.92, 16.0),
        ("res_480_small_anchor", 0.97, 0.98, 16.8),
    ]:
        tp = int(round(tiny_recall * 100))
        ev_path = tmp_path / f"{run_name}_test.json"
        ev_path.write_text(
            json.dumps(
                {
                    "run_name": run_name,
                    "ap50": ap50,
                    "by_scale": {
                        "tiny": {"recall": tiny_recall, "gt_count": 100, "tp": tp, "fn": 100 - tp},
                        "small": {"recall": 0.97, "gt_count": 100, "tp": 97, "fn": 3},
                        "medium_large": {"recall": 0.99, "gt_count": 100, "tp": 99, "fn": 1},
                    },
                    "latency": {"mean_ms": mean_ms, "fps": 1000.0 / mean_ms},
                }
            ),
            encoding="utf-8",
        )
        evals.append(ev_path)

    legend_kwargs_seen: list[dict[str, Any]] = []
    orig_legend = matplotlib.axes.Axes.legend

    def _spy_legend(self: matplotlib.axes.Axes, *args: Any, **kwargs: Any) -> Any:
        legend_kwargs_seen.append(dict(kwargs))
        return orig_legend(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "legend", _spy_legend)

    out_png = tmp_path / "high_tiny_recall.png"
    plot_scale_and_latency(evals, out_png)
    assert out_png.exists() and out_png.stat().st_size > 1000
    assert len(legend_kwargs_seen) == 1
    assert legend_kwargs_seen[0]["loc"] == "lower center"
    assert legend_kwargs_seen[0]["bbox_to_anchor"] == (0.5, 1.02)
    assert legend_kwargs_seen[0]["ncol"] == 3



def test_predict_pack_and_single_image_cli(tmp_path: Path) -> None:
    cfg = load_config("configs/res_480.yaml")
    model = build_model(cfg, pretrained=False)
    ckpt = tmp_path / "res_480_best.pt"
    torch.save({"model_state_dict": model.state_dict(), "run_name": "res_480"}, ckpt)

    pack = tmp_path / "test_pack"
    (pack / "img").mkdir(parents=True)
    (pack / "xml").mkdir(parents=True)
    img_path = pack / "img" / "00010.jpg"
    Image.new("RGB", (160, 120)).save(img_path)
    (pack / "xml" / "00010.xml").write_text(
        "<annotation><object><name>UAV</name><bndbox><xmin>20</xmin><ymin>20</ymin><xmax>50</xmax><ymax>50</ymax></bndbox></object></annotation>",
        encoding="utf-8",
    )

    out_csv = tmp_path / "preds.csv"
    vis_dir = tmp_path / "visuals"
    rows = run_test_pack_predictions([(Path("configs/res_480.yaml"), ckpt)], pack, out_csv, vis_dir)
    assert out_csv.exists() and len(rows) == 1 and rows[0]["sample_id"] == "00010" and rows[0]["run_name"] == "res_480"
    assert (vis_dir / "00010_comparison.png").exists()

    out_single = tmp_path / "single.png"
    res = predict_single_image(Path("configs/res_480.yaml"), ckpt, img_path, score_thresh=0.5, out_image=out_single)
    assert out_single.exists() and res["run_name"] == "res_480" and "boxes" in res and "scores" in res


def test_predict_pack_csv_schema_tp_fp_fn_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pack = tmp_path / "test_pack"
    (pack / "img").mkdir(parents=True)
    (pack / "xml").mkdir(parents=True)

    # Sample 00001: 2 GT boxes (one will be TP, one will be FN; plus 1 FP & 1 below-threshold pred)
    Image.new("RGB", (200, 150), color=(100, 120, 140)).save(pack / "img" / "00001.jpg")
    (pack / "xml" / "00001.xml").write_text(
        "<annotation>"
        "<object><name>UAV</name><bndbox><xmin>20</xmin><ymin>20</ymin><xmax>60</xmax><ymax>60</ymax></bndbox></object>"
        "<object><name>UAV</name><bndbox><xmin>120</xmin><ymin>80</ymin><xmax>160</xmax><ymax>120</ymax></bndbox></object>"
        "</annotation>",
        encoding="utf-8",
    )
    # Sample 00002: empty (0-object) image
    Image.new("RGB", (160, 120), color=(40, 40, 40)).save(pack / "img" / "00002.jpg")
    (pack / "xml" / "00002.xml").write_text("<annotation></annotation>", encoding="utf-8")

    ckpt_480 = tmp_path / "res_480_best.pt"
    ckpt_sa = tmp_path / "res_480_small_anchor_best.pt"
    torch.save({"model_state_dict": {}, "run_name": "res_480"}, ckpt_480)
    torch.save({"model_state_dict": {}, "run_name": "res_480_small_anchor"}, ckpt_sa)

    stub_outputs = {
        (200, 150): {
            "boxes": torch.tensor(
                [
                    [21.0, 21.0, 59.0, 59.0],  # TP for GT #0
                    [5.0, 100.0, 35.0, 130.0],  # FP above score_thresh
                    [120.0, 80.0, 160.0, 120.0],  # Below score_thresh -> GT #1 is FN
                ],
                dtype=torch.float32,
            ),
            "scores": torch.tensor([0.92, 0.70, 0.30], dtype=torch.float32),
            "labels": torch.tensor([1, 1, 1], dtype=torch.int64),
        },
        (160, 120): {
            "boxes": torch.zeros((0, 4), dtype=torch.float32),
            "scores": torch.zeros((0,), dtype=torch.float32),
            "labels": torch.zeros((0,), dtype=torch.int64),
        },
    }

    monkeypatch.setattr(
        "src.predict_pack.build_model",
        lambda cfg, pretrained=False: _StubDetector(stub_outputs),
    )

    out_csv = tmp_path / "out" / "test_pack_predictions.csv"
    vis_dir = tmp_path / "out" / "visuals"
    rc = predict_pack_main(
        [
            "--run",
            "configs/res_480.yaml",
            str(ckpt_480),
            "--run",
            "configs/res_480_small_anchor.yaml",
            str(ckpt_sa),
            "--test-pack-dir",
            str(pack),
            "--out-csv",
            str(out_csv),
            "--visuals-dir",
            str(vis_dir),
            "--score-thresh",
            "0.50",
            "--iou-thresh",
            "0.50",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    assert out_csv.exists()
    assert (vis_dir / "00001_comparison.png").exists()
    assert (vis_dir / "00002_comparison.png").exists()

    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert tuple(reader.fieldnames or ()) == PREDICTION_CSV_COLUMNS
        csv_rows = list(reader)

    assert len(csv_rows) == 4  # 2 samples x 2 runs
    first = [r for r in csv_rows if r["sample_id"] == "00001" and r["run_name"] == "res_480"][0]
    assert first["checkpoint_name"] == "res_480_best.pt"
    assert int(first["orig_w"]) == 200 and int(first["orig_h"]) == 150
    assert int(first["gt_count"]) == 2
    assert int(first["pred_count"]) == 2
    assert int(first["tp"]) == 1 and int(first["fp"]) == 1 and int(first["fn"]) == 1
    assert len(json.loads(first["gt_boxes"])) == 2
    assert len(json.loads(first["pred_boxes"])) == 2
    assert json.loads(first["pred_scores"]) == pytest.approx([0.92, 0.70])

    empty_row = [r for r in csv_rows if r["sample_id"] == "00002" and r["run_name"] == "res_480"][0]
    assert int(empty_row["gt_count"]) == 0
    assert int(empty_row["pred_count"]) == 0
    assert int(empty_row["tp"]) == 0 and int(empty_row["fp"]) == 0 and int(empty_row["fn"]) == 0

    # Mismatched checkpoint run_name must raise ValueError
    with pytest.raises(ValueError, match="run_name"):
        run_test_pack_predictions(
            [(Path("configs/res_800.yaml"), ckpt_480)],
            pack,
            tmp_path / "bad.csv",
            tmp_path / "bad_vis",
            device="cpu",
        )


def test_predict_single_schema_filtering_and_cli_stdout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    img_path = tmp_path / "sample.jpg"
    Image.new("RGB", (320, 240), color=(90, 110, 130)).save(img_path)

    ckpt = tmp_path / "res_800_best.pt"
    torch.save({"model_state_dict": {}, "run_name": "res_800"}, ckpt)

    stub_outputs = {
        (320, 240): {
            "boxes": torch.tensor(
                [
                    [10.0, 20.0, 40.0, 50.0],
                    [100.0, 120.0, 140.0, 160.0],
                    [200.0, 10.0, 240.0, 50.0],
                ],
                dtype=torch.float32,
            ),
            "scores": torch.tensor([0.65, 0.95, 0.25], dtype=torch.float32),
            "labels": torch.tensor([1, 1, 1], dtype=torch.int64),
        }
    }
    monkeypatch.setattr(
        "src.predict_single.build_model",
        lambda cfg, pretrained=False: _StubDetector(stub_outputs),
    )

    out_png = tmp_path / "annotated.png"
    rc = predict_single_main(
        [
            "--config",
            "configs/res_800.yaml",
            "--checkpoint",
            str(ckpt),
            "--image",
            str(img_path),
            "--score-thresh",
            "0.50",
            "--out-image",
            str(out_png),
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    assert out_png.exists() and out_png.stat().st_size > 1000

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["run_name"] == "res_800"
    assert payload["checkpoint"] == str(ckpt)
    assert payload["image"] == str(img_path)
    assert payload["orig_size"] == [320, 240]
    assert payload["score_thresh"] == pytest.approx(0.50)
    assert payload["num_detections"] == 2
    assert payload["scores"] == pytest.approx([0.95, 0.65])
    assert payload["boxes"][0] == pytest.approx([100.0, 120.0, 140.0, 160.0])
    assert payload["boxes"][1] == pytest.approx([10.0, 20.0, 40.0, 50.0])
    assert payload["inference_ms"] >= 0.0

    # Zero detections above threshold (and out_image=None) should also work cleanly
    zero_res = predict_single_image(
        Path("configs/res_800.yaml"),
        ckpt,
        img_path,
        score_thresh=0.99,
        out_image=None,
        device="cpu",
    )
    assert zero_res["num_detections"] == 0
    assert zero_res["boxes"] == []
    assert zero_res["scores"] == []

    # Checkpoint run_name mismatch must raise ValueError
    with pytest.raises(ValueError, match="run_name"):
        predict_single_image(
            Path("configs/res_480.yaml"),
            ckpt,
            img_path,
            score_thresh=0.50,
            out_image=None,
            device="cpu",
        )


def test_plot_curves_decomposed_2x2_fallback_medium_large_and_stride32_schematic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import matplotlib.figure
    from src.plot_curves import SCALE_LABELS, plot_stride32_schematic

    assert SCALE_LABELS["medium_large"] == "Medium/Large"

    suptitles_seen: list[str] = []
    axes_counts_seen: list[int] = []
    orig_savefig = matplotlib.figure.Figure.savefig

    def _spy_savefig(self: matplotlib.figure.Figure, *args: Any, **kwargs: Any) -> Any:
        if self._suptitle is not None:
            suptitles_seen.append(self._suptitle.get_text())
        axes_counts_seen.append(len(self.axes))
        return orig_savefig(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", _spy_savefig)

    # 1) Full epoch log with 4 sub-losses + val_ap50 -> 2x2 (4 axes), clean suptitle
    full_log = tmp_path / "res_800_epoch_log.csv"
    full_log.write_text(
        "run_name,epoch,train_total_loss,train_loss_classifier,train_loss_box_reg,"
        "train_loss_objectness,train_loss_rpn_box_reg,val_ap50,val_precision,val_recall,epoch_seconds,lr\n"
        "res_800,1,0.50,0.12,0.30,0.05,0.03,0.70,0.75,0.68,10.0,0.0002\n"
        "res_800,2,0.45,0.11,0.28,0.04,0.02,0.82,0.85,0.80,10.0,0.0001\n",
        encoding="utf-8",
    )
    out_2x2 = tmp_path / "loss_2x2.png"
    summary = plot_training_loss([full_log], out_2x2, x_axis="epoch")
    assert out_2x2.is_file() and out_2x2.stat().st_size > 1000
    assert "component_losses" in summary["res_800"]
    assert axes_counts_seen[-1] == 4
    assert suptitles_seen[-1] == "Anti-UAV Training Dynamics: Decomposed Losses and Validation AP50"

    # 2) Minimal epoch log without sub-loss columns -> backward-compatible 1x2 fallback
    min_log = tmp_path / "res_480_epoch_log.csv"
    min_log.write_text(
        "run_name,epoch,train_total_loss,val_ap50\n"
        "res_480,1,0.50,0.60\n"
        "res_480,2,0.42,0.72\n",
        encoding="utf-8",
    )
    out_1x2 = tmp_path / "loss_1x2.png"
    min_summary = plot_training_loss([min_log], out_1x2, x_axis="epoch")
    assert out_1x2.is_file() and "component_losses" not in min_summary["res_480"]
    assert axes_counts_seen[-1] == 2
    assert suptitles_seen[-1] == "Anti-UAV Training Loss and Validation AP50"

    # 3) Stride-32 schematic via direct API and standalone CLI flag
    direct_schematic = tmp_path / "stride_direct.png"
    assert plot_stride32_schematic(direct_schematic) == direct_schematic
    assert direct_schematic.is_file() and direct_schematic.stat().st_size > 1000

    cli_schematic = tmp_path / "stride_cli.png"
    rc = plot_curves_main(["--stride-schematic-out", str(cli_schematic)])
    assert rc == 0 and cli_schematic.is_file() and cli_schematic.stat().st_size > 1000


def test_predict_pack_lf_csv_config_validation_label_separation_and_zoom_inset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    from src.predict_pack import (
        COLOR_FN,
        COLOR_FP,
        _compute_zoom_inset_spec,
        _place_non_overlapping_labels,
        _rect_intersection_area,
    )

    # 1) Label collision avoidance on tightly clustered boxes + avoid_rect
    fig, ax = plt.subplots(figsize=(3.2, 1.8))
    try:
        ax.set_xlim(940.0, 1110.0)
        ax.set_ylim(730.0, 635.0)
        items = [
            {"box": [1014.5, 664.8, 1063.4, 683.8], "text": "FP 0.91", "color": COLOR_FP},
            {"box": [1015.0, 666.3, 1045.4, 680.3], "text": "FP 0.77", "color": COLOR_FP},
            {"box": [1013.0, 673.0, 1050.0, 689.0], "text": "FN", "color": COLOR_FN},
        ]
        avoid_badge = (943.0, 710.0, 995.0, 726.0)
        placed = _place_non_overlapping_labels(
            ax,
            items,
            xlim=(940.0, 1110.0),
            ylim=(635.0, 730.0),
            ax_w_in=1.4,
            ax_h_in=0.8,
            fontsize=7.6,
            box_rects=[tuple(item["box"]) for item in items],
            avoid_rects=[avoid_badge],
        )
        assert len(placed) == 3
        for i in range(len(placed)):
            assert _rect_intersection_area(placed[i], avoid_badge) == 0.0
            for j in range(i + 1, len(placed)):
                assert _rect_intersection_area(placed[i], placed[j]) == 0.0
    finally:
        plt.close(fig)

    # 2) Geometry-driven zoom inset triggers on tiny 1080p drone (4x-6x) and skips large 720p drone
    tiny_gt = np.array([[666.0, 645.0, 699.0, 660.0]], dtype=np.float64)
    tiny_spec = _compute_zoom_inset_spec(
        tiny_gt,
        [{"tp_boxes": [[666.2, 646.2, 702.9, 662.6]], "fp_boxes": []}],
        orig_w=1920,
        orig_h=1080,
    )
    assert tiny_spec is not None
    assert 4.0 <= tiny_spec["zoom"] <= 6.0

    large_gt = np.array([[502.0, 224.0, 769.0, 349.0]], dtype=np.float64)
    assert (
        _compute_zoom_inset_spec(
            large_gt,
            [{"tp_boxes": [[496.3, 220.8, 766.4, 354.8]], "fp_boxes": []}],
            orig_w=1280,
            orig_h=720,
        )
        is None
    )

    # 3) Controlled-config drift fails fast in run_test_pack_predictions; valid run writes pure LF CSV
    pack = tmp_path / "pack"
    (pack / "img").mkdir(parents=True)
    (pack / "xml").mkdir(parents=True)
    Image.new("RGB", (1920, 1080), color=(90, 110, 130)).save(pack / "img" / "00554.jpg")
    (pack / "xml" / "00554.xml").write_text(
        "<annotation><object><name>UAV</name><bndbox>"
        "<xmin>666</xmin><ymin>645</ymin><xmax>699</xmax><ymax>660</ymax>"
        "</bndbox></object></annotation>",
        encoding="utf-8",
    )
    ckpt_a = tmp_path / "res_800_best.pt"
    ckpt_b = tmp_path / "res_480_best.pt"
    torch.save({"model_state_dict": {}, "run_name": "res_800"}, ckpt_a)
    torch.save({"model_state_dict": {}, "run_name": "res_480"}, ckpt_b)

    drifted_cfg = tmp_path / "res_480.yaml"
    drifted_cfg.write_text(
        Path("configs/res_480.yaml").read_text(encoding="utf-8").replace("seed: 42", "seed: 99"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Controlled variable 'seed'"):
        run_test_pack_predictions(
            [(Path("configs/res_800.yaml"), ckpt_a), (drifted_cfg, ckpt_b)],
            pack,
            tmp_path / "drift.csv",
            tmp_path / "drift_vis",
            device="cpu",
        )

    stub_outputs = {
        (1920, 1080): {
            "boxes": torch.tensor([[666.2, 646.2, 702.9, 662.6]], dtype=torch.float32),
            "scores": torch.tensor([0.93], dtype=torch.float32),
            "labels": torch.tensor([1], dtype=torch.int64),
        }
    }
    monkeypatch.setattr(
        "src.predict_pack.build_model",
        lambda cfg, pretrained=False: _StubDetector(stub_outputs),
    )
    out_csv = tmp_path / "lf.csv"
    vis_dir = tmp_path / "vis"
    run_test_pack_predictions(
        [(Path("configs/res_800.yaml"), ckpt_a), (Path("configs/res_480.yaml"), ckpt_b)],
        pack,
        out_csv,
        vis_dir,
        device="cpu",
    )
    assert b"\r\n" not in out_csv.read_bytes()
    assert (vis_dir / "00554_comparison.png").is_file()

    # 4) Wide-tiny cluster exceeding 80% of 4x inset crop window skips inset cleanly (no box clipping)
    wide_tiny_spec = _compute_zoom_inset_spec(
        np.array([[500.0, 500.0, 520.0, 512.0]], dtype=np.float64),
        [{"tp_boxes": [], "fp_boxes": [[730.0, 500.0, 750.0, 512.0]]}],
        orig_w=1920,
        orig_h=1080,
    )
    assert wide_tiny_spec is None

    # 5) Dense 5-box corner cluster inside zoomed inset avoids both badge and box overlaps
    fig_c, ax_c = plt.subplots(figsize=(3.2, 1.8))
    try:
        ax_c.set_xlim(0.0, 150.0)
        ax_c.set_ylim(85.0, 0.0)
        corner_boxes = [
            (2.0, 2.0, 18.0, 12.0),
            (3.0, 3.0, 19.0, 13.0),
            (4.0, 4.0, 20.0, 14.0),
            (5.0, 3.0, 21.0, 13.0),
            (3.0, 5.0, 19.0, 15.0),
        ]
        corner_items = [
            {"box": list(corner_boxes[0]), "text": "FP 0.91", "color": COLOR_FP},
            {"box": list(corner_boxes[1]), "text": "FP 0.82", "color": COLOR_FP},
            {"box": list(corner_boxes[2]), "text": "FP 0.71", "color": COLOR_FP},
            {"box": list(corner_boxes[3]), "text": "FP 0.61", "color": COLOR_FP},
            {"box": list(corner_boxes[4]), "text": "FN", "color": COLOR_FN},
        ]
        corner_badge = (3.0, 68.0, 48.0, 82.0)
        placed_corner = _place_non_overlapping_labels(
            ax_c,
            corner_items,
            xlim=(0.0, 150.0),
            ylim=(0.0, 85.0),
            ax_w_in=1.4,
            ax_h_in=0.8,
            fontsize=7.6,
            box_rects=corner_boxes,
            avoid_rects=[corner_badge],
        )
        assert len(placed_corner) == 5
        for i, pr in enumerate(placed_corner):
            assert _rect_intersection_area(pr, corner_badge) == 0.0
            for cb in corner_boxes:
                assert _rect_intersection_area(pr, cb) == 0.0
            for j in range(i + 1, len(placed_corner)):
                assert _rect_intersection_area(pr, placed_corner[j]) == 0.0
    finally:
        plt.close(fig_c)


