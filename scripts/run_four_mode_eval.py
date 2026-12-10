"""
scripts/run_four_mode_eval.py
Runs a resume PDF through all 4 modes:
  1. LOCAL_FAST
  2. OPENAI_INDEPENDENT
  3. HYBRID_ACCURATE
  4. OPENAI_RECONCILED
Writes separate schema-compliant JSON files for each mode and, if a ground-truth
JSON is provided, computes accuracy metrics for each mode.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.accuracy_evaluator import evaluate_against_ground_truth
from src.orchestrator import ProcessingMode, ResumeParserOrchestrator
from src.schemas import to_target_resume_json


def run_eval(
    pdf_path: Path,
    out_dir: Path,
    ground_truth_path: Optional[Path] = None,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = pdf_path.stem
    pdf_bytes = pdf_path.read_bytes()

    orch = ResumeParserOrchestrator()
    extracted = orch.extract_document_data(pdf_bytes, pdf_path.name)
    original_text = extracted.get("text", "")

    gt_data: Optional[Dict[str, Any]] = None
    if ground_truth_path and ground_truth_path.exists():
        gt_data = json.loads(ground_truth_path.read_text(encoding="utf-8"))

    summary: Dict[str, Any] = {"file": str(pdf_path), "modes": {}}

    for mode in (
        ProcessingMode.LOCAL_FAST,
        ProcessingMode.OPENAI_INDEPENDENT,
        ProcessingMode.HYBRID_ACCURATE,
        ProcessingMode.OPENAI_RECONCILED,
    ):
        output, metrics = orch.parse(pdf_bytes, pdf_path.name, mode=mode)
        target_json = to_target_resume_json(output)

        mode_file = out_dir / f"{stem}_{mode.value}.json"
        mode_file.write_text(json.dumps(target_json, indent=2), encoding="utf-8")

        mode_summary: Dict[str, Any] = {
            "json_file": str(mode_file),
            "timings_ms": metrics.get("timings_ms", {}),
            "openai_extraction_telemetry": metrics.get("openai_extraction_telemetry"),
            "ai_invoked": metrics.get("ai_invoked", False),
            "ai_error": metrics.get("ai_error"),
            "manual_review_fields": output.metadata.manual_review_fields,
        }
        if mode == ProcessingMode.OPENAI_RECONCILED:
            rec_rep = metrics.get("reconciliation_report") or {}
            mode_summary["discrepancy_counts"] = rec_rep.get("summary_counts", {})
            mode_summary["human_verification_required"] = rec_rep.get(
                "human_verification_required", []
            )

        if gt_data is not None:
            eval_metrics = evaluate_against_ground_truth(
                target_json, gt_data, original_text=original_text
            )
            mode_summary["evaluation"] = eval_metrics.model_dump()

        summary["modes"][mode.value] = mode_summary

    report_file = out_dir / f"{stem}_summary.json"
    report_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-mode resume parser evaluation.")
    parser.add_argument("pdf_path", type=Path, help="Path to resume PDF")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "benchmark" / "reports" / "four_mode",
        help="Output directory for per-mode JSONs",
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=None,
        help="Optional manually verified ground-truth ResumeJSONSchema JSON",
    )
    args = parser.parse_args()
    summary = run_eval(args.pdf_path, args.out_dir, args.ground_truth)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
