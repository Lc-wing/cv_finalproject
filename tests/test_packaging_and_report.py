"""Tests for report .docx builder, compact project archiver, checkpoints, notebook, and docs."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest
from docx import Document
from PIL import Image

from report.build_report_docx import build_report_docx
from scripts.download_checkpoints import (
    _normalize_download_url,
    download_checkpoints,
    verify_sha256,
)
from src.build_submission import build_submission_zip

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_valid_config(
    path: Path,
    run_name: str,
    *,
    min_size: int = 800,
    max_size: int = 1333,
    anchor_sizes: list[int] | None = None,
    seed: int = 42,
) -> None:
    anchors = anchor_sizes if anchor_sizes is not None else [32, 64, 128, 256, 512]
    path.write_text(
        f"run_name: {run_name}\n"
        f"seed: {seed}\n"
        f"min_size: {min_size}\n"
        f"max_size: {max_size}\n"
        f"anchor_sizes: {anchors}\n"
        "aspect_ratios: [0.5, 1.0, 2.0]\n"
        "trainable_backbone_layers: 3\n"
        "epochs: 12\n"
        "batch_size: 8\n"
        "lr: 0.0002\n"
        "weight_decay: 0.0001\n"
        "warmup_steps: 200\n"
        "grad_clip_norm: 10.0\n"
        "hflip_prob: 0.5\n"
        "score_thresh: 0.5\n"
        "iou_thresh: 0.5\n"
        "num_workers: 2\n",
        encoding="utf-8",
    )


def _create_minimal_repo(root: Path) -> Path:
    """Create a minimal project repository layout and dummy report PDF."""
    (root / "configs").mkdir()
    (root / "src").mkdir()
    (root / "results" / "logs").mkdir(parents=True)
    (root / "submission_pack" / "test_pack" / "img").mkdir(parents=True)
    (root / "submission_pack" / "test_pack" / "xml").mkdir(parents=True)
    (root / "submission_pack" / "predictions").mkdir(parents=True)

    (root / "README.md").write_text("# Anti-UAV Detection Project\n", encoding="utf-8")
    (root / "requirements.txt").write_text("torch>=2.2.0\n", encoding="utf-8")
    (root / "src" / "train.py").write_text("# train\n", encoding="utf-8")
    _write_valid_config(root / "configs" / "res_800.yaml", "res_800")
    (root / "results" / "logs" / "res_800_epoch_log.csv").write_text(
        "run_name,epoch,train_total_loss\nres_800,1,0.5\n",
        encoding="utf-8",
    )
    Image.new("RGB", (64, 64)).save(root / "submission_pack" / "test_pack" / "img" / "00001.jpg")
    (root / "submission_pack" / "test_pack" / "xml" / "00001.xml").write_text(
        "<annotation/>",
        encoding="utf-8",
    )
    (root / "submission_pack" / "predictions" / "test_pack_predictions.csv").write_text(
        "sample_id,run_name\n00001,res_800\n",
        encoding="utf-8",
    )

    report_pdf = root / "report.pdf"
    report_pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
    return report_pdf


def test_build_submission_enforces_size_limit_and_run_name_consistency(tmp_path: Path) -> None:
    report_pdf = _create_minimal_repo(tmp_path)

    # Large dummy weights in checkpoints/ and stray .pt/.pth must never be bundled.
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "res_800_best.pt").write_bytes(b"\x00" * 4096)
    (tmp_path / "results" / "stray_weights.pth").write_bytes(b"\x00" * 2048)

    out_zip = tmp_path / "sub.zip"
    info = build_submission_zip(tmp_path, out_zip, report_pdf)
    assert out_zip.exists() and info["size_bytes"] <= 50 * 1024 * 1024
    assert info["size_bytes"] == out_zip.stat().st_size
    prior_bytes = out_zip.read_bytes()

    with zipfile.ZipFile(out_zip, "r") as zf:
        names = zf.namelist()
    assert "report.pdf" in names
    assert "README.md" in names
    assert "configs/res_800.yaml" in names
    assert "results/logs/res_800_epoch_log.csv" in names
    assert "submission_pack/predictions/test_pack_predictions.csv" in names
    assert not any(name.endswith((".pt", ".pth")) for name in names)
    assert not any(name.startswith("checkpoints/") for name in names)

    # Drift in raw CSV log run_name must fail hard
    (tmp_path / "results" / "logs" / "res_800_epoch_log.csv").write_text(
        "run_name,epoch,train_total_loss\nwrong_run,1,0.5\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="run_name"):
        build_submission_zip(tmp_path, out_zip, report_pdf)

    # Restore epoch log and verify drift in predictions CSV run_name fails hard
    (tmp_path / "results" / "logs" / "res_800_epoch_log.csv").write_text(
        "run_name,epoch,train_total_loss\nres_800,1,0.5\n",
        encoding="utf-8",
    )
    (tmp_path / "submission_pack" / "predictions" / "test_pack_predictions.csv").write_text(
        "sample_id,run_name\n00001,ghost_run\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="run_name"):
        build_submission_zip(tmp_path, out_zip, report_pdf)

    # Restore predictions CSV and verify config stem vs run_name drift fails hard
    (tmp_path / "submission_pack" / "predictions" / "test_pack_predictions.csv").write_text(
        "sample_id,run_name\n00001,res_800\n",
        encoding="utf-8",
    )
    _write_valid_config(tmp_path / "configs" / "res_800.yaml", "mismatched")
    with pytest.raises(ValueError, match="run_name"):
        build_submission_zip(tmp_path, out_zip, report_pdf)

    # Restore config and verify exceeding max_bytes fails atomically:
    # - new path is never created and leaves no sibling temp file
    # - existing valid out_zip is preserved untouched
    _write_valid_config(tmp_path / "configs" / "res_800.yaml", "res_800")
    new_oversized_zip = tmp_path / "oversized.zip"
    with pytest.raises(ValueError, match="exceeds"):
        build_submission_zip(tmp_path, new_oversized_zip, report_pdf, max_bytes=100)
    assert not new_oversized_zip.exists()
    assert not list(tmp_path.glob(".oversized.zip.tmp.*"))

    with pytest.raises(ValueError, match="exceeds"):
        build_submission_zip(tmp_path, out_zip, report_pdf, max_bytes=100)
    assert out_zip.exists() and out_zip.read_bytes() == prior_bytes


def test_build_submission_rejects_missing_required_deliverable(tmp_path: Path) -> None:
    report_pdf = _create_minimal_repo(tmp_path)
    (tmp_path / "README.md").unlink()
    with pytest.raises(FileNotFoundError, match="README.md"):
        build_submission_zip(tmp_path, tmp_path / "sub.zip", report_pdf)


def test_build_report_docx_and_sha256_helper(tmp_path: Path) -> None:
    out_docx = tmp_path / "default_report.docx"
    returned = build_report_docx(REPO_ROOT, out_docx)
    assert returned == out_docx
    assert out_docx.exists() and out_docx.stat().st_size > 100_000
    assert verify_sha256(out_docx, hashlib.sha256(out_docx.read_bytes()).hexdigest())
    assert not verify_sha256(out_docx, "0" * 64)

    built = Document(out_docx)
    non_empty_paras = [p.text.strip() for p in built.paragraphs if p.text.strip()]
    all_text = "\n".join(non_empty_paras)
    assert non_empty_paras[0] == "Computer Vision"
    assert "Final Project Report" in non_empty_paras[:3]
    assert "Small Targets at Speed" in all_text
    headings = [
        p.text.strip()
        for p in built.paragraphs
        if p.style.name in ("Heading 1", "Heading 2")
    ]
    assert headings == [
        "Abstract",
        "1  Introduction and Research Question",
        "2  Data and Annotations",
        "3  Methods",
        "Baseline",
        "Controlled Variants",
        "4  Experimental Setup and Evaluation",
        "Training and comparison",
        "Training Record and Loss Curves",
        "Evaluation",
        "5  Results and Discussion",
        "Interpretation and exploration",
        "6  Conclusion",
        "References",
    ]
    assert "[YOUR OWN WORDS]" not in all_text
    assert "8/10 TP (2 FP, 2 FN)" in all_text
    assert "4/10 TP (1 FP, 6 FN)" in all_text
    assert "5/10 TP (3 FP, 5 FN)" in all_text
    assert "32×32 px" in all_text
    assert "16.72 pp" in all_text
    assert "1.34 MiB" in all_text
    assert "539 exact image-and-XML duplicate pairs" in all_text
    # All 7 figures embedded (Fig 1 loss + Fig 2 scale/latency + Fig 3 schematic + Figs 4-7 visuals)
    assert len(built.inline_shapes) == 7
    # Tables 1, 2, and 3 (with bold Total row)
    assert len(built.tables) == 3
    assert len(built.tables[0].rows) == 4
    assert len(built.tables[1].rows) == 4
    assert len(built.tables[2].rows) == 11  # header + 9 samples + Total (10 GT)
    assert "Total" in built.tables[2].rows[-1].cells[0].text
    assert "8/10 TP" in built.tables[2].rows[-1].cells[3].text
    assert "4/10 TP" in built.tables[2].rows[-1].cells[4].text
    assert "5/10 TP" in built.tables[2].rows[-1].cells[5].text

    with zipfile.ZipFile(out_docx, "r") as zf:
        core_xml = zf.read("docProps/core.xml").decode("utf-8")
        app_xml = zf.read("docProps/app.xml").decode("utf-8")
        doc_xml = zf.read("word/document.xml").decode("utf-8")
    assert "李昌硕" in core_xml
    assert "<Pages>4</Pages>" not in app_xml
    assert doc_xml.count("noBreakHyphen") >= 50


def test_build_report_docx_custom_cover_header_and_template_metadata_sanitization(
    tmp_path: Path,
) -> None:
    # Create a mock template carrying stale author metadata to prove sanitization
    tpl = tmp_path / "stale_template.docx"
    tpl_doc = Document()
    tpl_doc.core_properties.author = "Stale Template Author"
    tpl_doc.core_properties.last_modified_by = "Other Editor"
    tpl_doc.add_paragraph("Placeholder Body")
    tpl_doc.save(tpl)

    out_docx = tmp_path / "custom_banner_report.docx"
    build_report_docx(
        REPO_ROOT,
        out_docx,
        template_path=tpl,
        author="李昌硕",
        student_id="1240000787",
        cover_header="TERM-HEADER-BANNER",
    )
    built = Document(out_docx)
    non_empty_paras = [p.text.strip() for p in built.paragraphs if p.text.strip()]
    assert non_empty_paras[0] == "TERM-HEADER-BANNER"
    assert "TERM-HEADER-BANNER" not in "\n".join(non_empty_paras[1:])
    assert "Placeholder Body" not in "\n".join(non_empty_paras)

    with zipfile.ZipFile(out_docx, "r") as zf:
        core_xml = zf.read("docProps/core.xml").decode("utf-8")
        app_xml = zf.read("docProps/app.xml").decode("utf-8")
    assert "Stale Template Author" not in core_xml
    assert "Other Editor" not in core_xml
    assert "李昌硕" in core_xml
    assert "<Application>python-docx</Application>" in app_xml


def test_download_checkpoints_manifest_placeholder_and_local_file(tmp_path: Path) -> None:
    # Repository manifest must declare all 3 controlled runs with valid URLs and SHA-256 digests
    repo_manifest = REPO_ROOT / "checkpoints_manifest.json"
    assert repo_manifest.is_file()
    manifest_data = json.loads(repo_manifest.read_text(encoding="utf-8"))
    entries = manifest_data["checkpoints"]
    assert {e["run_name"] for e in entries} == {"res_800", "res_480", "res_480_small_anchor"}
    for entry in entries:
        assert entry["url"].startswith("https://")
        assert len(entry["sha256"]) == 64
        int(entry["sha256"], 16)
        assert isinstance(entry["size_bytes"], int) and entry["size_bytes"] > 0

    # Downloading a placeholder manifest must fail cleanly with actionable message
    placeholder_manifest = tmp_path / "placeholder_manifest.json"
    placeholder_manifest.write_text(
        json.dumps(
            {
                "checkpoints": [
                    {
                        "run_name": "res_800",
                        "filename": "res_800_best.pt",
                        "url": "TBD_AFTER_GPU_TRAINING",
                        "sha256": "TBD_AFTER_GPU_TRAINING",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="TBD_AFTER_GPU_TRAINING|placeholder"):
        download_checkpoints(placeholder_manifest, tmp_path / "ckpts")

    # Local file:// download with valid SHA-256 and size_bytes succeeds and verifies checksum
    src_file = tmp_path / "res_800_best.pt"
    payload = b"fake-checkpoint-bytes-for-sha256-test"
    src_file.write_bytes(payload)
    good_sha = hashlib.sha256(payload).hexdigest()

    good_manifest = tmp_path / "good_manifest.json"
    good_manifest.write_text(
        json.dumps(
            {
                "checkpoints": [
                    {
                        "run_name": "res_800",
                        "filename": "res_800_best.pt",
                        "url": src_file.as_uri(),
                        "sha256": good_sha.upper(),  # test case-insensitivity
                        "size_bytes": len(payload),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "downloaded"
    downloaded = download_checkpoints(good_manifest, out_dir, run_names=["res_800"])
    assert downloaded["res_800"] == out_dir / "res_800_best.pt"
    assert verify_sha256(downloaded["res_800"], good_sha)

    # Corrupted SHA-256 must fail hard and not leave bad checkpoint in output_dir
    bad_manifest = tmp_path / "bad_manifest.json"
    bad_manifest.write_text(
        json.dumps(
            {
                "checkpoints": [
                    {
                        "run_name": "res_480",
                        "filename": "res_480_best.pt",
                        "url": src_file.as_uri(),
                        "sha256": "f" * 64,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SHA-256"):
        download_checkpoints(bad_manifest, out_dir)
    assert not (out_dir / "res_480_best.pt").exists()


def test_notebook_and_documentation_artifacts_are_valid() -> None:
    import ast

    nb_path = REPO_ROOT / "notebooks" / "run_experiments.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 8

    code_cells = [cell for cell in nb["cells"] if cell.get("cell_type") == "code"]
    assert len(code_cells) >= 10
    for idx, cell in enumerate(code_cells, start=1):
        src = "".join(cell.get("source", []))
        ast.parse(src, filename=f"run_experiments.ipynb:code_cell_{idx}")

    full_source = "\n".join(
        "".join(cell.get("source", [])) for cell in nb["cells"]
    )
    code_by_id = {
        cell["id"]: "".join(cell.get("source", []))
        for cell in code_cells
        if "id" in cell
    }

    # Cell 1: streaming run_cmd helper + Colab/Kaggle/Local anchored paths
    cell1 = code_by_id["cell-env-code"]
    assert "def run_cmd(" in cell1
    assert "subprocess.Popen(" in cell1
    assert "PYTHONUNBUFFERED" in cell1
    assert "CalledProcessError" in cell1
    assert 'DATA_DIR = Path("/content/data/dut_anti_uav")' in cell1
    assert 'DATA_DIR = Path("/kaggle/working/data/dut_anti_uav")' in cell1
    assert 'DATA_DIR = REPO_DIR / "data" / "dut_anti_uav"' in cell1
    assert 'cwd.name == "notebooks"' in cell1
    assert "/content/drive/MyDrive/CV_project" in cell1
    assert 'PREDICTIONS_DIR = STORAGE_ROOT / "submission_pack" / "predictions"' in cell1

    # No legacy blocking subprocess.run calls anywhere in code cells
    all_code = "\n".join("".join(c.get("source", [])) for c in code_cells)
    assert "subprocess.run(" not in all_code

    # Cell 2: configurable repo URL + local/Drive fallback + sys.path setup
    cell2 = code_by_id["cell-clone-code"]
    assert 'if PLATFORM != "Local":' in cell2
    assert "ANTI_UAV_REPO_URL" in cell2
    assert "sys.path.insert(0, str(REPO_DIR))" in cell2
    assert "run_cmd(" in cell2
    old_repo_slug = "".join(["Lc-", "wing/", "CV_", "final_", "project"])
    assert old_repo_slug not in full_source

    # Cell 3: idempotent src.prepare_data without weak img/-only --skip-download
    cell3 = code_by_id["cell-data-code"]
    assert "--skip-download" not in cell3
    assert "run_cmd(" in cell3

    # Cell 4: isolated smoke_runs directory outside RESULTS_DIR
    cell4 = code_by_id["cell-smoke-code"]
    assert 'STORAGE_ROOT / "smoke_runs" / "logs"' in cell4
    assert 'STORAGE_ROOT / "smoke_runs" / "checkpoints"' in cell4
    assert "RESULTS_DIR" not in cell4
    assert "run_cmd(" in cell4

    # Section 5b: optional checkpoint download cell
    cell_dl = code_by_id["cell-download-ckpt-code"]
    assert "scripts.download_checkpoints" in cell_dl
    assert "checkpoints_manifest.json" in cell_dl
    assert "run_cmd(" in cell_dl

    # Cells 5-7: streaming run_cmd
    for cid in ("cell-train-code", "cell-eval-code", "cell-plot-code"):
        assert "run_cmd(" in code_by_id[cid]

    # Cell 8: persisted PREDICTIONS_DIR, 01065.jpg reference sample, overlay outside FIGURES_DIR
    cell8 = code_by_id["cell-predict-code"]
    assert 'STORAGE_ROOT / "submission_pack" / "test_pack"' in cell8
    assert 'REPO_DIR / "submission_pack" / "test_pack"' in cell8
    assert 'PREDICTIONS_DIR / "test_pack_predictions.csv"' in cell8
    assert 'PREDICTIONS_DIR / "visuals"' in cell8
    assert '"01065.jpg"' in cell8
    assert "FIGURES_DIR" not in cell8
    assert "p.is_file()" in cell8 and "p.suffix.lower()" in cell8
    assert "run_cmd(" in cell8

    # Cell 9: binary MiB label
    assert "MiB" in code_by_id["cell-sha-code"]

    assert "/kaggle/working" in full_source
    for cmd in (
        "src.prepare_data",
        "src.train",
        "scripts.download_checkpoints",
        "src.eval",
        "src.plot_curves",
        "src.predict_pack",
        "src.predict_single",
    ):
        assert cmd in full_source

    readme_path = REPO_ROOT / "README.md"
    assert readme_path.is_file()
    readme_text = readme_path.read_text(encoding="utf-8")
    assert "AI Assistance Disclosure" in readme_text
    assert "aegean-ai/dut-anti-uav" in readme_text
    assert "scripts.download_checkpoints" in readme_text
    assert "src.build_submission" in readme_text
    assert "src.predict_single" in readme_text
    assert "/content/data/dut_anti_uav" in readme_text
    assert "216.54 MiB" in readme_text
    assert "smoke_runs/logs" in readme_text
    assert "--split-dir submission_pack/test_pack" in readme_text
    assert "AntiUAV_Detection_Report.pdf" in readme_text
    assert "AntiUAV_Detection_Submission.zip" in readme_text
    assert "01065" in readme_text

    readme_lower = readme_text.lower()
    disallowed_tokens = [
        "".join(["cs", "460"]),
        "".join(["spot", "-check"]),
        "".join(["spot", "_check"]),
        "".join(["check", "list"]),
        "".join(["50 ", "mb"]),
        "".join(["super", "powers"]),
    ]
    for token in disallowed_tokens:
        assert token not in readme_lower


def test_build_submission_checks_step_logs_eval_jsons_and_cli(tmp_path: Path) -> None:
    from src.build_submission import main as submission_main

    report_pdf = _create_minimal_repo(tmp_path)
    (tmp_path / "results" / "metrics").mkdir(parents=True)
    (tmp_path / "results" / "logs" / "res_800_step_log.csv").write_text(
        "run_name,epoch,step,global_step,total_loss\nres_800,1,1,1,0.4\n",
        encoding="utf-8",
    )
    (tmp_path / "results" / "metrics" / "res_800_test.json").write_text(
        json.dumps({"run_name": "res_800", "ap50": 0.7}),
        encoding="utf-8",
    )

    out_zip = tmp_path / "cli_sub.zip"
    rc = submission_main(
        [
            "--repo-root",
            str(tmp_path),
            "--report-pdf",
            str(report_pdf),
            "--out-zip",
            str(out_zip),
        ]
    )
    assert rc == 0 and out_zip.is_file()

    # Step log run_name drift must fail hard
    (tmp_path / "results" / "logs" / "res_800_step_log.csv").write_text(
        "run_name,epoch,step,global_step,total_loss\nwrong_step_run,1,1,1,0.4\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="run_name"):
        build_submission_zip(tmp_path, out_zip, report_pdf)

    # Restore step log and test eval JSON run_name drift
    (tmp_path / "results" / "logs" / "res_800_step_log.csv").write_text(
        "run_name,epoch,step,global_step,total_loss\nres_800,1,1,1,0.4\n",
        encoding="utf-8",
    )
    (tmp_path / "results" / "metrics" / "res_800_test.json").write_text(
        json.dumps({"run_name": "other_run", "ap50": 0.7}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="run_name"):
        build_submission_zip(tmp_path, out_zip, report_pdf)


def test_download_checkpoints_cli_verify_only_and_cache_hit(tmp_path: Path) -> None:
    from scripts.download_checkpoints import main as dl_main

    out_dir = tmp_path / "ckpts"
    out_dir.mkdir()
    payload = b"cached-checkpoint-content"
    cached = out_dir / "res_800_best.pt"
    cached.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "checkpoints": [
                    {
                        "run_name": "res_800",
                        "filename": "res_800_best.pt",
                        "url": "https://example.invalid/unreachable.pt",
                        "sha256": digest,
                        "size_bytes": len(payload),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    # Cache hit succeeds without making any network request
    rc = dl_main(["--manifest", str(manifest), "--out-dir", str(out_dir)])
    assert rc == 0

    # --verify-only also succeeds cleanly
    rc_verify = dl_main(
        ["--manifest", str(manifest), "--out-dir", str(out_dir), "--verify-only"]
    )
    assert rc_verify == 0

    # Path-traversal filename in manifest must be rejected
    bad_name_manifest = tmp_path / "traversal_manifest.json"
    bad_name_manifest.write_text(
        json.dumps(
            {
                "checkpoints": [
                    {
                        "run_name": "res_800",
                        "filename": "../escape.pt",
                        "url": "https://example.invalid/x.pt",
                        "sha256": digest,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="plain filename"):
        download_checkpoints(bad_name_manifest, out_dir)


def test_build_submission_allows_eda_and_validates_val_metrics_jsons(tmp_path: Path) -> None:
    report_pdf = _create_minimal_repo(tmp_path)
    metrics_dir = tmp_path / "results" / "metrics"
    metrics_dir.mkdir(parents=True)

    # Canonical EDA outputs from src.prepare_data (note eda_train_val.json ends with _val.json!)
    (metrics_dir / "eda_train_val.json").write_text(
        json.dumps(
            {
                "source_splits": ["train", "val"],
                "splits": {"train": {"num_images": 10}, "val": {"num_images": 5}},
                "scale_bins": {"edges": {"tiny_max": 0.01, "small_max": 0.05}},
            }
        ),
        encoding="utf-8",
    )
    (metrics_dir / "scale_bins.json").write_text(
        json.dumps({"edges": {"tiny_max": 0.01, "small_max": 0.05}}),
        encoding="utf-8",
    )
    (metrics_dir / "res_800_val.json").write_text(
        json.dumps({"run_name": "res_800", "split": "val", "ap50": 0.68}),
        encoding="utf-8",
    )

    out_zip = tmp_path / "sub_with_eda.zip"
    info = build_submission_zip(tmp_path, out_zip, report_pdf)
    assert out_zip.is_file() and info["size_bytes"] > 0

    with zipfile.ZipFile(out_zip, "r") as zf:
        names = set(zf.namelist())
    assert "results/metrics/eda_train_val.json" in names
    assert "results/metrics/scale_bins.json" in names
    assert "results/metrics/res_800_val.json" in names

    # Drifted *_val.json evaluation file must still fail hard
    (metrics_dir / "res_800_val.json").write_text(
        json.dumps({"run_name": "wrong_val_run", "split": "val", "ap50": 0.68}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="run_name"):
        build_submission_zip(tmp_path, out_zip, report_pdf)


def test_build_submission_enforces_full_run_sample_coverage_and_prunes_walk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os as real_os
    import src.build_submission as bs_mod

    report_pdf = _create_minimal_repo(tmp_path)

    # Add a second configured run without epoch log -> must fail
    _write_valid_config(tmp_path / "configs" / "res_480.yaml", "res_480", min_size=480, max_size=800)
    out_zip = tmp_path / "coverage.zip"
    with pytest.raises(ValueError, match="res_480"):
        build_submission_zip(tmp_path, out_zip, report_pdf)

    # Add res_480 epoch log, but omit res_480 from test_pack_predictions.csv -> must fail
    (tmp_path / "results" / "logs" / "res_480_epoch_log.csv").write_text(
        "run_name,epoch,train_total_loss\nres_480,1,0.6\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="res_480"):
        build_submission_zip(tmp_path, out_zip, report_pdf)

    # Include res_480 with a stale/unknown sample_id not in test_pack/img/ -> must fail
    (tmp_path / "submission_pack" / "predictions" / "test_pack_predictions.csv").write_text(
        "sample_id,run_name\n00001,res_800\n99999,res_480\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="99999"):
        build_submission_zip(tmp_path, out_zip, report_pdf)

    # Fix sample_id and verify os.walk prunes excluded dirs without descending into them
    (tmp_path / "submission_pack" / "predictions" / "test_pack_predictions.csv").write_text(
        "sample_id,run_name\n00001,res_800\n00001,res_480\n",
        encoding="utf-8",
    )
    (tmp_path / "data" / "nested_heavy").mkdir(parents=True)
    (tmp_path / "data" / "nested_heavy" / "img.jpg").write_bytes(b"img")
    (tmp_path / ".venv" / "lib" / "site-packages").mkdir(parents=True)
    (tmp_path / ".venv" / "lib" / "site-packages" / "pkg.py").write_text("# pkg\n", encoding="utf-8")

    visited_dirs: list[str] = []
    orig_walk = real_os.walk

    def tracking_walk(top: Path | str):
        for dirpath, dirnames, filenames in orig_walk(top):
            visited_dirs.append(Path(dirpath).relative_to(tmp_path).as_posix())
            yield dirpath, dirnames, filenames

    monkeypatch.setattr(bs_mod.os, "walk", tracking_walk)
    info = build_submission_zip(tmp_path, out_zip, report_pdf)
    assert out_zip.is_file() and info["runs"] == ["res_480", "res_800"]
    assert not any(
        d == "data" or d.startswith("data/") or d == ".venv" or d.startswith(".venv/")
        for d in visited_dirs
    )


def test_build_report_docx_preserves_a4_typography_tables_and_cli(
    tmp_path: Path,
) -> None:
    from docx.shared import Pt
    from report.build_report_docx import main as report_main

    out_docx = tmp_path / "cli_report.docx"
    rc = report_main(["--repo-root", str(REPO_ROOT), "--out-docx", str(out_docx)])
    assert rc == 0 and out_docx.is_file()

    built = Document(out_docx)
    sec = built.sections[0]
    assert abs(sec.page_width.inches - 8.2681) < 0.02
    assert abs(sec.page_height.inches - 11.6931) < 0.02
    assert abs(sec.left_margin.inches - 1.25) < 0.02
    assert abs(sec.top_margin.inches - 1.00) < 0.02

    # Heading 1 = 16 pt Bold Times New Roman, Heading 2 = 14 pt Bold Times New Roman
    h1_paras = [p for p in built.paragraphs if p.style.name == "Heading 1"]
    h2_paras = [p for p in built.paragraphs if p.style.name == "Heading 2"]
    assert len(h1_paras) == 7  # Sections 1-6 + References
    assert len(h2_paras) == 7  # Abstract, Baseline, Controlled Variants, Training..., Training Record..., Evaluation, Interpretation...
    assert h1_paras[0].runs[0].font.size == Pt(16)
    assert h1_paras[0].runs[0].font.name == "Times New Roman"
    assert h2_paras[0].runs[0].font.size == Pt(14)

    # All 3 tables present with bold Times New Roman header runs and all 9 sample IDs in Table 3
    for tbl in built.tables:
        for cell in tbl.rows[0].cells:
            assert cell.paragraphs[0].runs[0].bold is True
            assert cell.paragraphs[0].runs[0].font.name == "Times New Roman"

    sample_col = [row.cells[0].text.strip() for row in built.tables[2].rows[1:10]]
    assert sample_col == [
        "00045",
        "00548",
        "00554",
        "01065",
        "01541",
        "01808",
        "01902",
        "01982",
        "02137",
    ]
    all_text = "\n".join(p.text for p in built.paragraphs)
    for ref_idx in range(1, 9):
        assert f"[{ref_idx}] " in all_text


def test_build_submission_excludes_hidden_and_dev_dirs_and_enforces_cartesian_predictions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os as real_os
    import src.build_submission as bs_mod
    from src.prepare_data import IMAGE_EXTENSIONS as PREP_IMAGE_EXTENSIONS

    assert bs_mod.IMAGE_EXTENSIONS is PREP_IMAGE_EXTENSIONS

    report_pdf = _create_minimal_repo(tmp_path)

    # Add a second configured run and second test-pack sample (2 samples x 2 runs = 4 pairs)
    _write_valid_config(tmp_path / "configs" / "res_480.yaml", "res_480", min_size=480, max_size=800)
    (tmp_path / "results" / "logs" / "res_480_epoch_log.csv").write_text(
        "run_name,epoch,train_total_loss\nres_480,1,0.6\n",
        encoding="utf-8",
    )
    Image.new("RGB", (64, 64)).save(tmp_path / "submission_pack" / "test_pack" / "img" / "00002.jpg")
    (tmp_path / "submission_pack" / "test_pack" / "xml" / "00002.xml").write_text(
        "<annotation/>",
        encoding="utf-8",
    )

    pred_csv = tmp_path / "submission_pack" / "predictions" / "test_pack_predictions.csv"
    out_zip = tmp_path / "cartesian.zip"

    # 1) Partial Cartesian coverage (3 of 4 pairs: missing ('00002', 'res_480')) must fail hard
    pred_csv.write_text(
        "sample_id,run_name\n"
        "00001,res_800\n"
        "00001,res_480\n"
        "00002,res_800\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing required.*00002.*res_480"):
        build_submission_zip(tmp_path, out_zip, report_pdf)

    # 2) Duplicate (sample_id, run_name) row must fail hard
    pred_csv.write_text(
        "sample_id,run_name\n"
        "00001,res_800\n"
        "00001,res_800\n"
        "00001,res_480\n"
        "00002,res_800\n"
        "00002,res_480\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate"):
        build_submission_zip(tmp_path, out_zip, report_pdf)

    # 3) Exact full Cartesian coverage succeeds and prunes hidden/dev/temp dirs & files
    pred_csv.write_text(
        "sample_id,run_name\n"
        "00001,res_800\n"
        "00001,res_480\n"
        "00002,res_800\n"
        "00002,res_480\n",
        encoding="utf-8",
    )
    (tmp_path / "docs" / "notes").mkdir(parents=True)
    (tmp_path / "docs" / "notes" / "internal.md").write_text("# Internal\n", encoding="utf-8")
    (tmp_path / ".hidden_meta").mkdir(exist_ok=True)
    (tmp_path / ".hidden_meta" / "config.json").write_text('{"local": true}\n', encoding="utf-8")
    (tmp_path / ".gitignore").write_text(".venv/\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("[tool.pytest.ini_options]\n", encoding="utf-8")
    (tmp_path / "smoke_runs" / "logs").mkdir(parents=True)
    (tmp_path / "smoke_runs" / "logs" / "res_800_epoch_log.csv").write_text("x\n", encoding="utf-8")
    (tmp_path / "outputs").mkdir(exist_ok=True)
    (tmp_path / "outputs" / "sample.png").write_bytes(b"png")
    (tmp_path / "report").mkdir(exist_ok=True)
    (tmp_path / "report" / "draft.py").write_text("# Draft builder\n", encoding="utf-8")
    (tmp_path / "tests").mkdir(exist_ok=True)
    (tmp_path / "tests" / "test_dummy.py").write_text("# Test\n", encoding="utf-8")

    visited_dirs: list[str] = []
    orig_walk = real_os.walk

    def tracking_walk(top: Path | str):
        for dirpath, dirnames, filenames in orig_walk(top):
            visited_dirs.append(Path(dirpath).relative_to(tmp_path).as_posix())
            yield dirpath, dirnames, filenames

    monkeypatch.setattr(bs_mod.os, "walk", tracking_walk)
    info = build_submission_zip(tmp_path, out_zip, report_pdf)
    assert out_zip.is_file() and info["runs"] == ["res_480", "res_800"]

    with zipfile.ZipFile(out_zip, "r") as zf:
        names = set(zf.namelist())
    assert ".gitignore" not in names
    assert "pyproject.toml" not in names
    for excluded_dir in (".hidden_meta", "docs", "report", "tests", "smoke_runs", "outputs"):
        assert not any(
            name == excluded_dir or name.startswith(f"{excluded_dir}/") for name in names
        )
        assert not any(
            d == excluded_dir or d.startswith(f"{excluded_dir}/") for d in visited_dirs
        )


def test_build_submission_controlled_config_drift_and_relative_report_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _create_minimal_repo(repo)

    # 1) Relative --report-pdf resolves against --repo-root even when CWD is elsewhere
    nested_report = repo / "submission_build" / "report" / "AntiUAV_Detection_Report.pdf"
    nested_report.parent.mkdir(parents=True)
    nested_report.write_bytes(b"%PDF-1.4\n%%EOF\n")

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    out_zip = tmp_path / "rel_out.zip"
    info = build_submission_zip(
        repo,
        out_zip,
        Path("submission_build/report/AntiUAV_Detection_Report.pdf"),
    )
    assert out_zip.is_file() and info["report_pdf"] == "AntiUAV_Detection_Report.pdf"

    # 2) Controlled-variable drift (seed mismatch) between two YAML configs must fail hard
    _write_valid_config(repo / "configs" / "res_480.yaml", "res_480", min_size=480, max_size=800, seed=99)
    (repo / "results" / "logs" / "res_480_epoch_log.csv").write_text(
        "run_name,epoch,train_total_loss\nres_480,1,0.5\n",
        encoding="utf-8",
    )
    (repo / "submission_pack" / "predictions" / "test_pack_predictions.csv").write_text(
        "sample_id,run_name\n00001,res_800\n00001,res_480\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Controlled variable 'seed'"):
        build_submission_zip(repo, tmp_path / "drift.zip", nested_report)


def test_download_checkpoints_edge_cases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io
    import scripts.download_checkpoints as dl_mod

    payload = b"binary-checkpoint-payload"
    good_sha = hashlib.sha256(payload).hexdigest()
    src_file = tmp_path / "res_800_best.pt"
    src_file.write_bytes(payload)

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "checkpoints": [
                    {
                        "run_name": "res_800",
                        "filename": "res_800_best.pt",
                        "url": "https://example.invalid/res_800_best.pt",
                        "sha256": good_sha,
                        "size_bytes": len(payload),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    # 1) --verify-only on nonexistent dir raises FileNotFoundError and MUST NOT create directory
    missing_dir = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError):
        download_checkpoints(manifest, missing_dir, verify_only=True)
    assert not missing_dir.exists()

    # 2) Strict Google Drive hostname matching
    norm_ok, is_gd_ok = _normalize_download_url(
        "https://drive.google.com/file/d/194mwB_4aQ2TRUvg_dST3CU2eW0MGzjrl/view?usp=sharing"
    )
    assert is_gd_ok is True and "drive.usercontent.google.com/download?id=194mwB_4aQ2TRUvg_dST3CU2eW0MGzjrl" in norm_ok

    for spoofed in (
        "https://evil-drive.google.com.attacker.test/file/d/194mwB_4aQ2TRUvg_dST3CU2eW0MGzjrl/view",
        "https://notdrive.google.com/file/d/194mwB_4aQ2TRUvg_dST3CU2eW0MGzjrl/view",
    ):
        norm_bad, is_gd_bad = _normalize_download_url(spoofed)
        assert is_gd_bad is False and norm_bad == spoofed

    # 3) HTTP Content-Type: text/html interstitial raises RuntimeError and cleans up .part
    class _FakeResp:
        def __init__(self, body: bytes, content_type: str) -> None:
            self._buf = io.BytesIO(body)
            self.headers = {"Content-Type": content_type}

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    out_dir = tmp_path / "dl_out"
    monkeypatch.setattr(
        dl_mod.urllib.request,
        "urlopen",
        lambda req, timeout=120: _FakeResp(b"<!DOCTYPE html><html>Quota exceeded</html>", "text/html; charset=utf-8"),
    )
    with pytest.raises(RuntimeError, match="HTML"):
        download_checkpoints(manifest, out_dir)
    assert not (out_dir / "res_800_best.pt.part").exists()
    assert not (out_dir / "res_800_best.pt").exists()

    # Also catches HTML payload even with application/octet-stream header
    monkeypatch.setattr(
        dl_mod.urllib.request,
        "urlopen",
        lambda req, timeout=120: _FakeResp(b"<html><body>Virus scan warning</body></html>", "application/octet-stream"),
    )
    with pytest.raises(RuntimeError, match="HTML"):
        download_checkpoints(manifest, out_dir)
    assert not (out_dir / "res_800_best.pt.part").exists()

    # 4) size_bytes mismatch detected before SHA-256 on download and on --verify-only
    monkeypatch.setattr(
        dl_mod.urllib.request,
        "urlopen",
        lambda req, timeout=120: _FakeResp(b"short", "application/octet-stream"),
    )
    with pytest.raises(ValueError, match="Size mismatch"):
        download_checkpoints(manifest, out_dir)
    assert not (out_dir / "res_800_best.pt.part").exists()

    (out_dir / "res_800_best.pt").write_bytes(b"short")
    with pytest.raises(ValueError, match="Size mismatch"):
        download_checkpoints(manifest, out_dir, verify_only=True)
    (out_dir / "res_800_best.pt").unlink()

    # 5) KeyboardInterrupt during download cleans up .part file
    def _interrupt_download(_url: str, dest_part: Path) -> None:
        dest_part.write_bytes(b"partial-bytes")
        raise KeyboardInterrupt("simulated Ctrl-C")

    monkeypatch.setattr(dl_mod, "_download_to_path", _interrupt_download)
    with pytest.raises(KeyboardInterrupt):
        download_checkpoints(manifest, out_dir)
    assert not (out_dir / "res_800_best.pt.part").exists()

    # 6) CLI --runs with zero arguments fails parser validation (nargs="+")
    with pytest.raises(SystemExit):
        dl_mod.main(["--manifest", str(manifest), "--out-dir", str(out_dir), "--runs"])


def test_notebook_local_launch_from_notebooks_subdir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "project_root"
    (repo / "configs").mkdir(parents=True)
    (repo / "notebooks").mkdir(parents=True)
    monkeypatch.chdir(repo / "notebooks")

    nb = json.loads((REPO_ROOT / "notebooks" / "run_experiments.ipynb").read_text(encoding="utf-8"))
    env_cell = next(c for c in nb["cells"] if c.get("id") == "cell-env-code")
    env_src = "".join(env_cell["source"])

    # Execute only the path resolution logic up to os.environ setup in Local mode (without nvidia-smi)
    trimmed_src = env_src.split("try:\n    run_cmd([\"nvidia-smi\"])")[0]
    ns: dict[str, object] = {}
    exec(trimmed_src, ns)  # noqa: S102

    assert ns["PLATFORM"] == "Local"
    assert ns["REPO_DIR"] == repo
    assert ns["STORAGE_ROOT"] == repo
    assert ns["DATA_DIR"] == repo / "data" / "dut_anti_uav"

