"""Phase 5 submission packager and verifier for code.zip, output.csv, and chat_transcript.zip."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

_CODE_ROOT = str(Path(__file__).resolve().parent)
if _CODE_ROOT not in sys.path:
    sys.path.insert(0, _CODE_ROOT)

from config import (  # noqa: E402
    CODE_DIR,
    CODE_EVALUATION_DIR,
    DATASET_DIR,
    EVALUATION_DIR,
    OUTPUT_CSV_PATH,
    REPO_ROOT,
    TRACES_DIR,
)
from evaluation.main import run_evaluation  # noqa: E402
from schemas.contracts import OUTPUT_CSV_COLUMNS, CampaignPlanRow  # noqa: E402

FORBIDDEN_TOP_OR_SUB_DIRS = {
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".git",
    ".vscode",
    ".idea",
    "build",
    "dist",
    "resources",
    "dataset",
    "checkpoints",
}
FORBIDDEN_FILE_NAMES = {".env"}
FORBIDDEN_SUFFIXES = {".pyc", ".pyo", ".sqlite", ".db", ".mp4", ".jpg", ".jpeg", ".png", ".zip"}
JSON_CSV_COLUMNS = (
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
)


def _is_forbidden_dir_name(name: str) -> bool:
    return name in FORBIDDEN_TOP_OR_SUB_DIRS or name.endswith(".egg-info")


def _should_exclude_from_code_zip(rel_path: Path) -> bool:
    parts = rel_path.parts
    if any(_is_forbidden_dir_name(p) for p in parts):
        return True
    name = rel_path.name
    if name in FORBIDDEN_FILE_NAMES or name.startswith(".env.") and name != ".env.example":
        return True
    if rel_path.suffix.lower() in FORBIDDEN_SUFFIXES:
        return True
    return False


def _copy_tree_filtered(src_dir: Path, dst_dir: Path, *, exclude_dirs: set[str] | None = None) -> None:
    excl = exclude_dirs or set()
    for root, dirs, files in os.walk(src_dir):
        rel_root = Path(root).relative_to(src_dir)
        dirs[:] = [
            d
            for d in dirs
            if not _is_forbidden_dir_name(d) and d not in excl
        ]
        for fname in files:
            rel_file = rel_root / fname
            if _should_exclude_from_code_zip(rel_file):
                continue
            target = dst_dir / rel_file
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(root) / fname, target)


def _zip_directory(src_dir: Path, zip_path: Path) -> list[str]:
    if zip_path.exists():
        zip_path.unlink()
    members: list[str] = []
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(src_dir.rglob("*")):
            if file_path.is_file():
                arcname = file_path.relative_to(src_dir).as_posix()
                zf.write(file_path, arcname=arcname)
                members.append(arcname)
    return members


def _verify_code_zip_contents(
    zip_path: Path,
    *,
    expected_trace_members: list[str] | None = None,
) -> list[str]:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        with zipfile.ZipFile(zip_path, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                raise AssertionError(f"Corrupted ZIP member in {zip_path}: {bad}")
            zf.extractall(tmp_dir)
            members = zf.namelist()

        # Required top-level / report entries inside code.zip
        required = [
            "main.py",
            "README.md",
            "pyproject.toml",
            ".env.example",
            "evaluation/evaluation.md",
            "evaluation/usage_report.md",
        ]
        for req in required:
            if not (tmp_dir / req).is_file():
                raise AssertionError(f"Missing required entry '{req}' inside {zip_path}")

        if expected_trace_members is not None:
            missing_traces = [m for m in expected_trace_members if not (tmp_dir / m).is_file()]
            if missing_traces:
                raise AssertionError(
                    f"Missing {len(missing_traces)} expected trace files inside {zip_path}: {missing_traces[:5]}"
                )

        # Forbidden entries check
        for m in members:
            p = Path(m)
            if any(_is_forbidden_dir_name(part) for part in p.parts):
                raise AssertionError(f"Forbidden directory inside {zip_path}: {m}")
            if p.name == ".env" or (p.name.startswith(".env.") and p.name != ".env.example"):
                raise AssertionError(f"Forbidden .env secret inside {zip_path}: {m}")
            if p.suffix.lower() in FORBIDDEN_SUFFIXES:
                raise AssertionError(f"Forbidden file extension inside {zip_path}: {m}")

        return members


def _verify_output_csv(
    csv_path: Path,
    *,
    mode: str,
    dataset_dir: Path,
    traces_dir: Path | None = None,
    run_name: str | None = None,
) -> dict[str, Any]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Output CSV not found: {csv_path}")

    raw_bytes = csv_path.read_bytes()
    if b"\r" in raw_bytes:
        raise AssertionError(f"{csv_path} contains CR (\\r/CRLF) bytes; UTF-8 LF-only required.")

    req_file = "sample_marketing_requests.csv" if mode == "sample" else "marketing_requests.csv"
    with (dataset_dir / req_file).open("r", encoding="utf-8", newline="") as f:
        expected_ids = [r["case_id"] for r in csv.DictReader(f)]

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != OUTPUT_CSV_COLUMNS:
            raise AssertionError(f"Invalid CSV header: {reader.fieldnames} != {OUTPUT_CSV_COLUMNS}")
        rows = list(reader)

    if len(rows) != len(expected_ids):
        raise AssertionError(f"Expected {len(expected_ids)} rows for mode={mode}, got {len(rows)}")

    seen_ids = [r["case_id"] for r in rows]
    if len(set(seen_ids)) != len(expected_ids) or set(seen_ids) != set(expected_ids):
        raise AssertionError(f"case_id coverage mismatch for mode={mode}")

    # Validate every row through Pydantic, zero NaNs, and single-line compact JSON cells
    for r in rows:
        for col, val in r.items():
            if val is None or val.strip().lower() == "nan":
                raise AssertionError(f"NaN/None cell in {r['case_id']} col={col}")
        for jcol in JSON_CSV_COLUMNS:
            cell = r[jcol]
            if "\n" in cell or "\r" in cell:
                raise AssertionError(f"Multiline JSON cell in {r['case_id']} col={jcol}")
            compact = json.dumps(json.loads(cell), separators=(",", ":"), ensure_ascii=False)
            if cell != compact:
                raise AssertionError(f"Non-compact JSON cell in {r['case_id']} col={jcol}")
        CampaignPlanRow.from_csv_dict(r)

    # Run Tier 1 evaluator check
    with tempfile.TemporaryDirectory() as tmp_eval:
        eval_summary = run_evaluation(
            input_csv=csv_path,
            dataset_label=mode,
            traces_dir=traces_dir,
            run_name=run_name or mode,
            run_tier2=False,
            output_md=Path(tmp_eval) / "tier1_check.md",
            dataset_dir=dataset_dir,
        )
    if eval_summary["tier1_passed"] != len(expected_ids):
        raise AssertionError(
            f"Tier 1 check failed: {eval_summary['tier1_passed']}/{len(expected_ids)} passed "
            f"(clusters={eval_summary['failure_clusters']})"
        )
    return {"rows_verified": len(rows), "tier1_passed": eval_summary["tier1_passed"], "expected_case_ids": expected_ids}


def _verify_reports(eval_md: Path, usage_md: Path, *, expected_verdicts: int) -> None:
    if not eval_md.is_file() or not eval_md.read_text(encoding="utf-8").strip():
        raise AssertionError(f"Missing or empty evaluation report: {eval_md}")
    if not usage_md.is_file() or not usage_md.read_text(encoding="utf-8").strip():
        raise AssertionError(f"Missing or empty usage report: {usage_md}")

    eval_text = eval_md.read_text(encoding="utf-8")
    verdict_section = eval_text.split("## Per-Case Verdicts", 1)[-1]
    if "\n## " in verdict_section:
        verdict_section = verdict_section.split("\n## ", 1)[0]
    verdict_rows = [ln for ln in verdict_section.splitlines() if ln.startswith("| case_")]
    if len(verdict_rows) != expected_verdicts:
        raise AssertionError(
            f"evaluation.md has {len(verdict_rows)} case verdict rows, expected {expected_verdicts}"
        )


def _build_chat_transcript_zip(
    *,
    repo_root: Path,
    log_path: Path,
    agent_trace_dir: Path | None,
    agent_trace_zip: Path | None,
    dest_zip: Path,
    allow_no_coding_assistant: bool = False,
) -> dict[str, Any]:
    if not log_path.is_file():
        raise FileNotFoundError(f"Development transcript log.txt not found: {log_path}")

    inner_zip_path = agent_trace_zip or (repo_root / "agent-trace.zip")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        staged_inner = tmp_dir / "agent-trace.zip"

        dir_files = (
            [p for p in sorted(agent_trace_dir.rglob("*")) if p.is_file()]
            if (agent_trace_dir is not None and agent_trace_dir.is_dir())
            else []
        )
        if dir_files:
            # Build agent-trace.zip preserving agent-trace/<tool>/...
            with zipfile.ZipFile(staged_inner, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for p in dir_files:
                    arc = (Path("agent-trace") / p.relative_to(agent_trace_dir)).as_posix()
                    zf.write(p, arcname=arc)
        elif inner_zip_path.is_file():
            shutil.copy2(inner_zip_path, staged_inner)
        elif allow_no_coding_assistant:
            empty_dir = tmp_dir / "agent-trace"
            empty_dir.mkdir(parents=True, exist_ok=True)
            (empty_dir / "README.txt").write_text(
                "No coding-assistant session used (--no-coding-assistant explicitly supplied).\n",
                encoding="utf-8",
            )
            with zipfile.ZipFile(staged_inner, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.write(empty_dir / "README.txt", arcname="agent-trace/README.txt")
        else:
            raise FileNotFoundError(
                "No coding-assistant session trace archive supplied. Pass --agent-trace-dir, "
                "--agent-trace-zip, or place a real agent-trace.zip at repo root "
                "(or pass --no-coding-assistant explicitly if no coding assistant was used)."
            )

        if dest_zip.exists():
            dest_zip.unlink()
        with zipfile.ZipFile(dest_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(log_path, arcname="log.txt")
            zf.write(staged_inner, arcname="agent-trace.zip")

        # Verify unzip of chat_transcript.zip
        verify_dir = tmp_dir / "verify_chat"
        with zipfile.ZipFile(dest_zip, "r") as zf:
            if zf.testzip() is not None:
                raise AssertionError(f"Corrupt entry in {dest_zip}")
            names = sorted(zf.namelist())
            if names != ["agent-trace.zip", "log.txt"]:
                raise AssertionError(f"chat_transcript.zip root must contain only log.txt & agent-trace.zip, got {names}")
            zf.extractall(verify_dir)
        with zipfile.ZipFile(verify_dir / "agent-trace.zip", "r") as zf_inner:
            if zf_inner.testzip() is not None:
                raise AssertionError("Corrupt entry in inner agent-trace.zip")
            inner_members = [m for m in zf_inner.namelist() if not m.endswith("/")]
            if not inner_members:
                raise AssertionError("Inner agent-trace.zip is empty.")
            if not allow_no_coding_assistant and inner_members == ["agent-trace/README.txt"]:
                raise AssertionError(
                    "Inner agent-trace.zip only contains placeholder agent-trace/README.txt; "
                    "supply real exported session traces or pass --no-coding-assistant."
                )

    return {"chat_transcript_zip": str(dest_zip), "root_members": ["agent-trace.zip", "log.txt"], "inner_members": inner_members}


def package_submission(
    *,
    mode: str = "scored",
    run_name: str | None = None,
    output_csv: Path | None = None,
    eval_md: Path | None = None,
    usage_md: Path | None = None,
    traces_dir: Path | None = None,
    code_dir: Path | None = None,
    dataset_dir: Path | None = None,
    repo_root: Path | None = None,
    log_path: Path | None = None,
    agent_trace_dir: Path | None = None,
    agent_trace_zip: Path | None = None,
    allow_no_coding_assistant: bool = False,
    out_code_zip: Path | None = None,
    out_chat_zip: Path | None = None,
) -> dict[str, Any]:
    """Assemble, sync, package, and verify code.zip, output.csv, and chat_transcript.zip."""
    root = repo_root or REPO_ROOT
    c_dir = code_dir or CODE_DIR
    d_dir = dataset_dir or DATASET_DIR
    t_dir = traces_dir or TRACES_DIR
    rname = run_name or mode

    csv_path = output_csv or (OUTPUT_CSV_PATH if mode == "scored" else root / "sample_run_output.csv")
    src_eval_md = eval_md or (EVALUATION_DIR / "evaluation.md")
    src_usage_md = usage_md or (EVALUATION_DIR / "usage_report.md")
    code_eval_dir = c_dir / "evaluation"

    # 1. Verify output.csv + Tier 1 pass
    csv_stats = _verify_output_csv(
        csv_path,
        mode=mode,
        dataset_dir=d_dir,
        traces_dir=t_dir,
        run_name=rname,
    )
    expected_ids: list[str] = csv_stats.pop("expected_case_ids")

    # 2. Sync evaluation.md and usage_report.md into code/evaluation/ if source differs
    code_eval_dir.mkdir(parents=True, exist_ok=True)
    dst_eval_md = code_eval_dir / "evaluation.md"
    dst_usage_md = code_eval_dir / "usage_report.md"
    if src_eval_md.is_file() and src_eval_md.resolve() != dst_eval_md.resolve():
        shutil.copy2(src_eval_md, dst_eval_md)
    if src_usage_md.is_file() and src_usage_md.resolve() != dst_usage_md.resolve():
        shutil.copy2(src_usage_md, dst_usage_md)

    _verify_reports(dst_eval_md, dst_usage_md, expected_verdicts=len(expected_ids))

    # 3. Verify all expected per-case traces exist before staging code.zip
    run_traces_src = t_dir / rname
    if not run_traces_src.is_dir():
        raise FileNotFoundError(f"Required agent trace directory not found: {run_traces_src}")
    missing_traces = [cid for cid in expected_ids if not (run_traces_src / f"{cid}.json").is_file()]
    if missing_traces:
        raise AssertionError(
            f"Missing {len(missing_traces)}/{len(expected_ids)} required trace files in {run_traces_src}: "
            f"{missing_traces[:5]}"
        )

    # 4. Stage clean code/ + pyproject.toml + .env.example + agent traces -> code.zip
    code_zip_path = out_code_zip or (root / "code.zip")
    with tempfile.TemporaryDirectory() as stage_tmp:
        stage_dir = Path(stage_tmp) / "code_stage"
        stage_dir.mkdir(parents=True, exist_ok=True)
        # Copy filtered code/ (excluding any nested traces/checkpoints if present)
        _copy_tree_filtered(c_dir, stage_dir, exclude_dirs={"traces", "checkpoints"})

        # Copy pyproject.toml & .env.example from repo_root if not already inside stage_dir
        for manifest_name in ("pyproject.toml", ".env.example"):
            src_m = root / manifest_name
            if src_m.is_file() and not (stage_dir / manifest_name).exists():
                shutil.copy2(src_m, stage_dir / manifest_name)

        # Stage agent traces into traces/<run_name>/ inside code.zip
        dst_traces = stage_dir / "traces" / rname
        dst_traces.mkdir(parents=True, exist_ok=True)
        for tf in sorted(run_traces_src.glob("*")):
            if tf.is_file() and not _should_exclude_from_code_zip(Path("traces") / rname / tf.name):
                shutil.copy2(tf, dst_traces / tf.name)

        _zip_directory(stage_dir, code_zip_path)

    expected_trace_members = [f"traces/{rname}/{cid}.json" for cid in expected_ids]
    code_members = _verify_code_zip_contents(code_zip_path, expected_trace_members=expected_trace_members)

    # 5. Build and verify chat_transcript.zip
    chat_zip_path = out_chat_zip or (root / "chat_transcript.zip")
    chat_info = _build_chat_transcript_zip(
        repo_root=root,
        log_path=log_path or (root / "log.txt"),
        agent_trace_dir=agent_trace_dir or (root / "agent-trace" if (root / "agent-trace").is_dir() else None),
        agent_trace_zip=agent_trace_zip,
        dest_zip=chat_zip_path,
        allow_no_coding_assistant=allow_no_coding_assistant,
    )

    return {
        "mode": mode,
        "output_csv": str(csv_path),
        **csv_stats,
        "code_zip": str(code_zip_path),
        "code_zip_member_count": len(code_members),
        **chat_info,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Package and verify HackerRank Orchestrate submission.")
    parser.add_argument("--mode", choices=("sample", "scored"), default="scored")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--output-csv", type=Path, default=None)
    parser.add_argument("--eval-md", type=Path, default=None)
    parser.add_argument("--usage-md", type=Path, default=None)
    parser.add_argument("--traces-dir", type=Path, default=TRACES_DIR)
    parser.add_argument("--agent-trace-dir", type=Path, default=None)
    parser.add_argument("--agent-trace-zip", type=Path, default=None)
    parser.add_argument(
        "--no-coding-assistant",
        action="store_true",
        help="Explicitly allow packaging without exported coding-assistant session traces.",
    )
    args = parser.parse_args(argv)

    summary = package_submission(
        mode=args.mode,
        run_name=args.run_name,
        output_csv=args.output_csv,
        eval_md=args.eval_md,
        usage_md=args.usage_md,
        traces_dir=args.traces_dir,
        agent_trace_dir=args.agent_trace_dir,
        agent_trace_zip=args.agent_trace_zip,
        allow_no_coding_assistant=args.no_coding_assistant,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
