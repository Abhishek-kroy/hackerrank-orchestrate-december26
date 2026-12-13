"""Phase 5 offline exit-gate tests: submission packager, forbidden exclusions, and unzip checks."""

from __future__ import annotations

import csv
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import pytest

from config import CODE_DIR, DATASET_DIR, REPO_ROOT
from evaluation.main import run_evaluation
from package_submission import (
    _verify_output_csv,
    _verify_reports,
    package_submission,
)


def test_package_submission_excludes_forbidden_and_unzips_cleanly(tmp_path: Path) -> None:
    # Stage a synthetic workspace copy of code/ plus forbidden files inside it to prove strict filtering
    fake_code = tmp_path / "code"
    shutil.copytree(
        CODE_DIR,
        fake_code,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "traces", "checkpoints"),
    )
    # Inject forbidden artifacts inside fake_code to test exclusion
    (fake_code / ".env").write_text("GEMINI_API_KEY=secret\n", encoding="utf-8")
    (fake_code / ".venv" / "Scripts").mkdir(parents=True)
    (fake_code / ".venv" / "Scripts" / "python.exe").write_bytes(b"exe")
    (fake_code / "resources").mkdir()
    (fake_code / "resources" / "paper.pdf").write_bytes(b"pdf")
    (fake_code / "dataset").mkdir()
    (fake_code / "dataset" / "ads.sqlite").write_bytes(b"sqlite")
    (fake_code / "__pycache__").mkdir()
    (fake_code / "__pycache__" / "main.cpython-313.pyc").write_bytes(b"pyc")
    (fake_code / "nested_backup.zip").write_bytes(b"PK\x05\x06" + b"\x00" * 18)
    (fake_code / ".vscode").mkdir()
    (fake_code / ".vscode" / "settings.json").write_text("{}", encoding="utf-8")
    (fake_code / ".idea").mkdir()
    (fake_code / ".idea" / "misc.xml").write_text("<project/>", encoding="utf-8")
    (fake_code / "build").mkdir()
    (fake_code / "build" / "artifact.txt").write_text("x", encoding="utf-8")
    (fake_code / "dist").mkdir()
    (fake_code / "dist" / "pkg.whl").write_bytes(b"whl")
    (fake_code / "orch.egg-info").mkdir()
    (fake_code / "orch.egg-info" / "PKG-INFO").write_text("Name: orch\n", encoding="utf-8")

    # Create valid sample CSV with LF endings (normalize sample_output.csv to LF)
    sample_csv = tmp_path / "sample_run_output.csv"
    sample_text = (DATASET_DIR / "sample_output.csv").read_text(encoding="utf-8").replace("\r\n", "\n")
    sample_csv.write_bytes(sample_text.encode("utf-8"))

    # Create mock traces for all 37 sample cases
    traces_dir = tmp_path / "traces"
    run_traces = traces_dir / "sample"
    run_traces.mkdir(parents=True)
    with sample_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            cid = row["case_id"]
            (run_traces / f"{cid}.json").write_text(
                json.dumps(
                    {
                        "case_id": cid,
                        "tool_trace": [{"tool": "run_allocator_tool"}, {"tool": "simulate_allocation_and_test"}],
                        "messages": [],
                        "repair_rounds": 0,
                    }
                ),
                encoding="utf-8",
            )

    # Generate valid evaluation.md (37 verdicts) and usage_report.md
    eval_dir = tmp_path / "evaluation"
    eval_md = eval_dir / "evaluation.md"
    run_evaluation(
        input_csv=sample_csv,
        dataset_label="sample",
        traces_dir=traces_dir,
        run_name="sample",
        run_tier2=False,
        output_md=eval_md,
    )
    usage_md = eval_dir / "usage_report.md"
    usage_md.write_text("# Token Usage\n- **Requests in Run:** 37\n", encoding="utf-8")

    # Stage log.txt and agent-trace/
    fake_log = tmp_path / "log.txt"
    fake_log.write_text("## [2026-12-12T18:13:46+05:30] SESSION START\n", encoding="utf-8")
    agent_trace_dir = tmp_path / "agent-trace"
    (agent_trace_dir / "antigravity" / "conv-1" / ".system_generated" / "logs").mkdir(parents=True)
    (agent_trace_dir / "antigravity" / "conv-1" / ".system_generated" / "logs" / "transcript.jsonl").write_text(
        "{}\n", encoding="utf-8"
    )

    out_code_zip = tmp_path / "code.zip"
    out_chat_zip = tmp_path / "chat_transcript.zip"

    summary = package_submission(
        mode="sample",
        run_name="sample",
        output_csv=sample_csv,
        eval_md=eval_md,
        usage_md=usage_md,
        traces_dir=traces_dir,
        code_dir=fake_code,
        dataset_dir=DATASET_DIR,
        repo_root=REPO_ROOT,
        log_path=fake_log,
        agent_trace_dir=agent_trace_dir,
        out_code_zip=out_code_zip,
        out_chat_zip=out_chat_zip,
    )
    assert summary["rows_verified"] == 37
    assert summary["tier1_passed"] == 37
    assert out_code_zip.is_file()
    assert out_chat_zip.is_file()

    # Verify extracted contents explicitly
    with zipfile.ZipFile(out_code_zip, "r") as zf:
        names = set(zf.namelist())
        assert "main.py" in names
        assert "README.md" in names
        assert "pyproject.toml" in names
        assert ".env.example" in names
        assert "data/db.py" in names  # Python data package MUST remain included!
        assert "evaluation/evaluation.md" in names
        assert "evaluation/usage_report.md" in names
        assert "traces/sample/case_01.json" in names
        # Forbidden exclusions
        assert ".env" not in names
        assert not any(n.startswith(".venv/") for n in names)
        assert not any(n.startswith("resources/") for n in names)
        assert not any(n.startswith("dataset/") for n in names)
        assert not any(n.endswith(".pyc") for n in names)
        assert not any(n.endswith(".zip") for n in names)
        assert not any(n.startswith((".vscode/", ".idea/", "build/", "dist/")) for n in names)
        assert not any(".egg-info/" in n for n in names)

    with zipfile.ZipFile(out_chat_zip, "r") as zf:
        assert sorted(zf.namelist()) == ["agent-trace.zip", "log.txt"]


def test_packager_rejects_bad_csv_and_incomplete_reports(tmp_path: Path) -> None:
    # 1. CRLF rejection
    bad_csv = tmp_path / "crlf.csv"
    bad_csv.write_bytes((DATASET_DIR / "sample_output.csv").read_text(encoding="utf-8").replace("\n", "\r\n").encode("utf-8"))
    with pytest.raises(AssertionError, match="CRLF"):
        _verify_output_csv(bad_csv, mode="sample", dataset_dir=DATASET_DIR)

    # 2. Incomplete evaluation.md verdict count rejection
    eval_md = tmp_path / "evaluation.md"
    eval_md.write_text("| case_01 | **PASS** |\n", encoding="utf-8")
    usage_md = tmp_path / "usage_report.md"
    usage_md.write_text("# Usage\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="expected 37"):
        _verify_reports(eval_md, usage_md, expected_verdicts=37)

    # 3. Lone CR byte rejection and non-compact / multiline JSON rejection
    sample_text = (DATASET_DIR / "sample_output.csv").read_text(encoding="utf-8").replace("\r\n", "\n")
    cr_csv = tmp_path / "lone_cr.csv"
    cr_csv.write_bytes(sample_text.replace("\n", "\r").encode("utf-8"))
    with pytest.raises(AssertionError, match="CR"):
        _verify_output_csv(cr_csv, mode="sample", dataset_dir=DATASET_DIR)

    rows = list(csv.DictReader(sample_text.splitlines()))
    rows[0]["allocations_json"] = json.dumps(json.loads(rows[0]["allocations_json"]), indent=2)
    multiline_csv = tmp_path / "multiline.csv"
    with multiline_csv.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(AssertionError, match="Multiline JSON"):
        _verify_output_csv(multiline_csv, mode="sample", dataset_dir=DATASET_DIR)

    rows[0]["allocations_json"] = json.dumps(json.loads(rows[0]["allocations_json"]))  # default ", " / ": " spacing
    spaced_csv = tmp_path / "noncompact.csv"
    with spaced_csv.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(AssertionError, match="Non-compact JSON"):
        _verify_output_csv(spaced_csv, mode="sample", dataset_dir=DATASET_DIR)


def test_packager_requires_all_traces_and_real_coding_assistant_archive(tmp_path: Path) -> None:
    fake_code = tmp_path / "code"
    shutil.copytree(CODE_DIR, fake_code, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "traces", "checkpoints"))
    sample_csv = tmp_path / "sample_run_output.csv"
    sample_text = (DATASET_DIR / "sample_output.csv").read_text(encoding="utf-8").replace("\r\n", "\n")
    sample_csv.write_bytes(sample_text.encode("utf-8"))

    traces_dir = tmp_path / "traces"
    run_traces = traces_dir / "sample"
    run_traces.mkdir(parents=True)
    with sample_csv.open("r", encoding="utf-8", newline="") as f:
        all_cids = [r["case_id"] for r in csv.DictReader(f)]
    # Omit the last trace file to test strict trace-completeness check
    for cid in all_cids[:-1]:
        (run_traces / f"{cid}.json").write_text(
            json.dumps({"case_id": cid, "tool_trace": [{"tool": "run_allocator_tool"}, {"tool": "simulate_allocation_and_test"}]}),
            encoding="utf-8",
        )

    eval_md = tmp_path / "evaluation" / "evaluation.md"
    eval_md.parent.mkdir(parents=True)
    eval_md.write_text("## Per-Case Verdicts\n" + "".join(f"| {cid} | **PASS** |\n" for cid in all_cids), encoding="utf-8")
    usage_md = tmp_path / "evaluation" / "usage_report.md"
    usage_md.write_text("# Token Usage\n", encoding="utf-8")
    fake_log = tmp_path / "log.txt"
    fake_log.write_text("## SESSION START\n", encoding="utf-8")

    # 1. Missing trace file -> AssertionError
    with pytest.raises(AssertionError, match="Missing 1/37 required trace files"):
        package_submission(
            mode="sample",
            run_name="sample",
            output_csv=sample_csv,
            eval_md=eval_md,
            usage_md=usage_md,
            traces_dir=traces_dir,
            code_dir=fake_code,
            dataset_dir=DATASET_DIR,
            repo_root=REPO_ROOT,
            log_path=fake_log,
            allow_no_coding_assistant=True,
            out_code_zip=tmp_path / "code.zip",
            out_chat_zip=tmp_path / "chat.zip",
        )

    # Supply the missing trace file -> now fails on missing coding-assistant archive by default
    (run_traces / f"{all_cids[-1]}.json").write_text(
        json.dumps({"case_id": all_cids[-1], "tool_trace": [{"tool": "run_allocator_tool"}, {"tool": "simulate_allocation_and_test"}]}),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="No coding-assistant session trace archive supplied"):
        package_submission(
            mode="sample",
            run_name="sample",
            output_csv=sample_csv,
            eval_md=eval_md,
            usage_md=usage_md,
            traces_dir=traces_dir,
            code_dir=fake_code,
            dataset_dir=DATASET_DIR,
            repo_root=REPO_ROOT,
            log_path=fake_log,
            out_code_zip=tmp_path / "code.zip",
            out_chat_zip=tmp_path / "chat.zip",
        )

    # With explicit allow_no_coding_assistant=True, packaging succeeds
    res = package_submission(
        mode="sample",
        run_name="sample",
        output_csv=sample_csv,
        eval_md=eval_md,
        usage_md=usage_md,
        traces_dir=traces_dir,
        code_dir=fake_code,
        dataset_dir=DATASET_DIR,
        repo_root=REPO_ROOT,
        log_path=fake_log,
        allow_no_coding_assistant=True,
        out_code_zip=tmp_path / "code.zip",
        out_chat_zip=tmp_path / "chat.zip",
    )
    assert res["inner_members"] == ["agent-trace/README.txt"]
