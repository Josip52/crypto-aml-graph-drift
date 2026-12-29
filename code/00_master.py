"""Master Reproducibility Pipeline (00_master.py).

Runs the entire empirical analysis, Nature-style figure generation, and manuscript
Word/PDF export in deterministic order (global SEED = 42 across all scripts) and
logs step timings and exit codes to `outputs/master_run.log`.

Usage:
  # Full end-to-end rerun (assumes raw Elliptic CSVs exist in data/raw/)
  python code/00_master.py

  # Include raw dataset download step (requires Kaggle credentials / network)
  python code/00_master.py --download

  # Clean intermediate processed/output artifacts before rerunning from scratch
  python code/00_master.py --clean

  # Skip Word COM PDF export (useful on headless Linux/macOS without MS Word)
  python code/00_master.py --docx-only
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "code"
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "outputs"
LOG_PATH = OUT_DIR / "master_run.log"


def resolve_python_for_step(step_name: str) -> str:
    """Use project .venv Python for modeling/figures and system/conda Python for Word COM if needed."""
    venv_py = ROOT / ".venv" / "Scripts" / "python.exe"
    if step_name == "07_export_manuscript_docx_pdf.py":
        # Prefer current interpreter if python-docx is installed, else fallback to sys.executable
        return sys.executable
    if venv_py.exists():
        return str(venv_py)
    return sys.executable


def clean_generated_artifacts() -> None:
    """Safely clear regenerable intermediate files without ever touching data/raw/."""
    for target in [PROC_DIR, OUT_DIR / "tables", OUT_DIR / "figures", OUT_DIR / "figures_zh"]:
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)


def run_step(script_name: str, extra_args: list[str] | None = None, log_fh=None) -> float:
    script_path = CODE_DIR / script_name
    py_exe = resolve_python_for_step(script_name)
    cmd = [py_exe, str(script_path)] + (extra_args or [])
    header = f"\n[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] >>> Running: {' '.join(cmd)}\n"
    print(header, end="", flush=True)
    if log_fh:
        log_fh.write(header)
        log_fh.flush()

    t0 = time.perf_counter()
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    elapsed = time.perf_counter() - t0

    if proc.stdout:
        print(proc.stdout, end="")
        if log_fh:
            log_fh.write(proc.stdout)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr, end="")
        if log_fh:
            log_fh.write(proc.stderr)

    status = f"<<< Finished {script_name} in {elapsed:.2f}s (exit code {proc.returncode})\n"
    print(status, flush=True)
    if log_fh:
        log_fh.write(status)
        log_fh.flush()

    if proc.returncode != 0:
        raise RuntimeError(f"Step {script_name} failed with exit code {proc.returncode}")
    return elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end reproducibility runner for the Elliptic AML study.")
    parser.add_argument("--download", action="store_true", help="Run 00_download_elliptic.py before EDA.")
    parser.add_argument("--clean", action="store_true", help="Clear data/processed and outputs before running.")
    parser.add_argument("--skip-export", action="store_true", help="Skip Word/PDF manuscript export (step 07).")
    parser.add_argument("--docx-only", action="store_true", help="Pass --docx-only to step 07 (skip Word COM PDF).")
    args = parser.parse_args()

    if args.clean:
        print("Cleaning regenerable intermediate/output directories (data/raw/ untouched)...")
        clean_generated_artifacts()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    steps: list[tuple[str, list[str]]] = []
    if args.download:
        steps.append(("00_download_elliptic.py", []))
    else:
        required_raw = [
            RAW_DIR / "elliptic_txs_features.csv",
            RAW_DIR / "elliptic_txs_classes.csv",
            RAW_DIR / "elliptic_txs_edgelist.csv",
        ]
        missing = [str(p) for p in required_raw if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Missing raw Elliptic files (pass --download to fetch): {missing}")

    steps.extend(
        [
            ("01_eda_and_graph_features.py", []),
            ("02_train_ablation_models.py", []),
            ("03_temporal_drift_analysis.py", []),
            ("04_shap_and_robustness.py", []),
            ("08_p1_supplementary_experiments.py", []),
            ("05_export_paper_assets.py", []),
            ("06_export_chinese_figures.py", []),
        ]
    )
    if not args.skip_export:
        export_args = ["--docx-only"] if args.docx_only else []
        steps.append(("07_export_manuscript_docx_pdf.py", export_args))

    t_total = time.perf_counter()
    with LOG_PATH.open("w", encoding="utf-8") as log_fh:
        log_fh.write(f"Master Reproducibility Run — {datetime.now().isoformat()}\n")
        for script_name, extra_args in steps:
            run_step(script_name, extra_args, log_fh=log_fh)
        summary = f"\nAll {len(steps)} steps succeeded in {time.perf_counter() - t_total:.2f}s.\n"
        print(summary)
        log_fh.write(summary)


if __name__ == "__main__":
    main()
