"""
scripts/evaluate_accuracy.py
Benchmark evaluation harness calculating Precision, Recall, F1 Score,
and Hallucination Rate across resume parsing components.

Usage:
    # Run benchmark with default golden evaluation set
    python scripts/evaluate_accuracy.py

    # Detailed per-resume evaluation report
    python scripts/evaluate_accuracy.py --detailed

    # Output metrics to JSON file
    python scripts/evaluate_accuracy.py --json-out benchmark_results.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.orchestrator import ProcessingMode, ResumeOrchestrator
from src.schemas import ResumeOutput

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("evaluator")


def compute_set_metrics(extracted: Set[str], ground_truth: Set[str]) -> Dict[str, float]:
    """
    Computes precision, recall, and F1 score between two sets of string tokens/entities.
    Normalizes case and whitespace.
    """
    norm_ext = {re.sub(r"\s+", " ", item.strip().lower()) for item in extracted if item and item.strip()}
    norm_gt = {re.sub(r"\s+", " ", item.strip().lower()) for item in ground_truth if item and item.strip()}

    if not norm_ext and not norm_gt:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not norm_ext or not norm_gt:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    true_positives = len(norm_ext & norm_gt)
    precision = true_positives / len(norm_ext) if norm_ext else 0.0
    recall = true_positives / len(norm_gt) if norm_gt else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def _normalize_token(text: Optional[str]) -> str:
    """Strips punctuation and lowercases."""
    return re.sub(r"[^\w\s]", "", str(text or "")).strip().lower()


def compute_education_metrics(
    extracted: List[Dict[str, Any]],
    ground_truth: List[Dict[str, Any]],
) -> Dict[str, float]:
    """
    Computes precision, recall, and F1 for education entries using
    degree level/acronym and institution token overlap.
    """
    if not extracted and not ground_truth:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not extracted or not ground_truth:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    matched_gt: Set[int] = set()
    tp = 0

    for ext in extracted:
        ext_deg = _normalize_token(ext.get("degree"))
        ext_field = _normalize_token(ext.get("field_of_study"))
        ext_inst = set(_normalize_token(ext.get("institution")).split())

        for idx, gt in enumerate(ground_truth):
            if idx in matched_gt:
                continue
            gt_deg = _normalize_token(gt.get("degree"))
            gt_inst = set(_normalize_token(gt.get("institution")).split())

            # Degree matches if either starts with or contains the core acronym
            degree_match = False
            if ext_deg and gt_deg:
                degree_match = (
                    ext_deg in gt_deg
                    or gt_deg in ext_deg
                    or (ext_field and ext_field in gt_deg)
                )

            # Institution matches if words overlap significantly
            inst_overlap = False
            if ext_inst and gt_inst:
                overlap = len(ext_inst & gt_inst)
                if overlap >= min(len(ext_inst), len(gt_inst)) or (overlap >= 2):
                    inst_overlap = True
            elif not ext_inst or not gt_inst:
                # Same campus/continuation block
                inst_overlap = True

            if degree_match and inst_overlap:
                matched_gt.add(idx)
                tp += 1
                break

    precision = tp / len(extracted) if extracted else 0.0
    recall = tp / len(ground_truth) if ground_truth else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def compute_field_accuracy(extracted_val: Optional[str], gt_val: Optional[str]) -> float:
    """Exact/normalized match comparison for individual string fields."""
    if extracted_val is None and gt_val is None:
        return 1.0
    if not extracted_val or not gt_val:
        return 0.0
    norm_e = _normalize_token(extracted_val)
    norm_g = _normalize_token(gt_val)
    return 1.0 if norm_e == norm_g or norm_g in norm_e or norm_e in norm_g else 0.0


def compute_hallucination_rate(
    extracted_entities: List[str],
    source_document_text: str,
) -> float:
    """
    Calculates the fraction of extracted entities/values that do NOT appear
    anywhere in the raw source document text (verbatim substring check).
    """
    if not extracted_entities:
        return 0.0

    clean_source = source_document_text.lower()
    hallucinations = 0
    total_checked = 0

    for item in extracted_entities:
        if not item or not isinstance(item, str):
            continue
        cleaned = item.strip().lower()
        if len(cleaned) < 2:
            continue
        total_checked += 1
        if cleaned not in clean_source:
            hallucinations += 1

    return round(hallucinations / total_checked, 4) if total_checked > 0 else 0.0


# Curated Golden Evaluation Dataset
DEFAULT_BENCHMARK_DATASET: List[Dict[str, Any]] = [
    {
        "id": "bench_01_backend_standard",
        "raw_text": (
            "Alex Mercer\n"
            "alex.mercer@example.com | +1-555-0199 | San Francisco, CA\n"
            "linkedin.com/in/alexmercer | github.com/alexmercer\n\n"
            "SUMMARY\n"
            "Senior Backend Engineer with 5+ years of experience designing microservices.\n\n"
            "EDUCATION\n"
            "University of California, Berkeley\n"
            "B.S. in Computer Science | 2018 - 2022 | GPA: 3.85/4.0\n\n"
            "TECHNICAL SKILLS\n"
            "Languages: Python, Go, C++, SQL\n"
            "Frameworks: FastAPI, Django, Flask\n"
            "Cloud & DevOps: Docker, Kubernetes, AWS, PostgreSQL, Redis\n\n"
            "EXPERIENCE\n"
            "Stripe\n"
            "Backend Software Engineer | 2022 - Present\n"
            "Architected high-throughput payment processing pipeline handling 10k req/sec.\n\n"
            "PROJECTS\n"
            "Distributed Key-Value Store\n"
            "Lead Developer\n"
            "Implemented Raft consensus algorithm in Go with 99.99% availability."
        ),
        "ground_truth": {
            "profile": {
                "full_name": "Alex Mercer",
                "email": "alex.mercer@example.com",
                "phone": "+1-555-0199",
                "location": "San Francisco, CA",
            },
            "skills": [
                "Python", "Go", "C++", "SQL", "FastAPI", "Django",
                "Flask", "Docker", "Kubernetes", "AWS", "PostgreSQL", "Redis"
            ],
            "education": [
                {
                    "institution": "University of California, Berkeley",
                    "degree": "B.S. in Computer Science",
                    "end_date": "2022",
                }
            ],
            "experience": [
                {
                    "company": "Stripe",
                    "role": "Backend Software Engineer",
                }
            ],
            "projects": [
                {
                    "title": "Distributed Key-Value Store",
                }
            ],
        },
    },
    {
        "id": "bench_02_data_science_multiline",
        "raw_text": (
            "Priya Sharma\n"
            "priya.sharma@aiml.edu | +91 98765 43210 | Bengaluru, India\n\n"
            "PROFESSIONAL SUMMARY\n"
            "Data Scientist specializing in Computer Vision and Natural Language Processing.\n\n"
            "EDUCATION\n"
            "IIT Madras\n"
            "M.Tech in Data Science | 2021 - 2023 | CGPA: 9.1/10\n"
            "B.Tech in Information Technology | 2017 - 2021 | CGPA: 8.7/10\n\n"
            "SKILLS\n"
            "Machine Learning: PyTorch, TensorFlow, Scikit-Learn, Pandas, NumPy\n"
            "Technologies: Python, SQL, Git, Linux, Docker\n\n"
            "EXPERIENCE\n"
            "Amazon\n"
            "Data Scientist Intern | Jun 2022 - Dec 2022\n"
            "Trained transformer models for customer review sentiment classification.\n\n"
            "PROJECTS\n"
            "Autonomous Driving Lane Detector\n"
            "Built real-time OpenCV lane segmentation model achieving 45 FPS on Jetson Nano."
        ),
        "ground_truth": {
            "profile": {
                "full_name": "Priya Sharma",
                "email": "priya.sharma@aiml.edu",
                "location": "Bengaluru, India",
            },
            "skills": [
                "PyTorch", "TensorFlow", "Scikit-Learn", "Pandas",
                "NumPy", "Python", "SQL", "Git", "Linux", "Docker"
            ],
            "education": [
                {
                    "institution": "IIT Madras",
                    "degree": "M.Tech in Data Science",
                    "end_date": "2023",
                },
                {
                    "institution": "IIT Madras",
                    "degree": "B.Tech in Information Technology",
                    "end_date": "2021",
                },
            ],
            "experience": [
                {
                    "company": "Amazon",
                    "role": "Data Scientist Intern",
                }
            ],
            "projects": [
                {
                    "title": "Autonomous Driving Lane Detector",
                }
            ],
        },
    },
    {
        "id": "bench_03_minimalist_fresher",
        "raw_text": (
            "David Chen\n"
            "david.chen@gatech.edu\n"
            "Atlanta, GA\n\n"
            "EDUCATION\n"
            "Georgia Institute of Technology\n"
            "B.S. Computer Science, Expected May 2025\n\n"
            "TECHNICAL SKILLS\n"
            "Java, Python, C, React, Node.js, Git\n\n"
            "PROJECTS\n"
            "Real-time Chat Application\n"
            "Developed WebSocket messaging service using Node.js and React."
        ),
        "ground_truth": {
            "profile": {
                "full_name": "David Chen",
                "email": "david.chen@gatech.edu",
                "location": "Atlanta, GA",
            },
            "skills": ["Java", "Python", "C", "React", "Node.js", "Git"],
            "education": [
                {
                    "institution": "Georgia Institute of Technology",
                    "degree": "B.S. Computer Science",
                    "end_date": "May 2025",
                }
            ],
            "projects": [
                {
                    "title": "Real-time Chat Application",
                }
            ],
        },
    },
]


def evaluate_dataset(
    dataset: List[Dict[str, Any]],
    mode: ProcessingMode = ProcessingMode.LOCAL_FAST,
) -> Dict[str, Any]:
    """
    Runs parser evaluation against a labelled benchmark dataset and
    computes system-wide precision, recall, F1, and hallucination rates.
    """
    orchestrator = ResumeOrchestrator(default_mode=mode)

    aggregate_results: Dict[str, Any] = {
        "num_samples": len(dataset),
        "profile_accuracy": [],
        "skills_precision": [],
        "skills_recall": [],
        "skills_f1": [],
        "education_f1": [],
        "experience_f1": [],
        "projects_f1": [],
        "hallucination_rate": [],
        "per_sample_details": [],
    }

    for item in dataset:
        sample_id = item["id"]
        raw_text = item["raw_text"]
        gt = item["ground_truth"]

        parsed, _ = orchestrator.parse(raw_text, f"{sample_id}.txt", mode=mode)
        parsed_dict = parsed.model_dump()

        # 1. Profile Accuracy
        gt_prof = gt.get("profile", {})
        prof_scores = []
        for field in ["full_name", "email", "location"]:
            if field in gt_prof:
                ext_val = parsed_dict.get("profile", {}).get(field)
                score = compute_field_accuracy(ext_val, gt_prof[field])
                prof_scores.append(score)
        sample_prof_acc = sum(prof_scores) / len(prof_scores) if prof_scores else 1.0
        aggregate_results["profile_accuracy"].append(sample_prof_acc)

        # 2. Skills Precision / Recall / F1
        ext_skills = set(parsed_dict.get("technical_skills", {}).get("technologies", []))
        gt_skills = set(gt.get("skills", []))
        skills_metrics = compute_set_metrics(ext_skills, gt_skills)
        aggregate_results["skills_precision"].append(skills_metrics["precision"])
        aggregate_results["skills_recall"].append(skills_metrics["recall"])
        aggregate_results["skills_f1"].append(skills_metrics["f1"])

        # 3. Education F1
        edu_metrics = compute_education_metrics(
            parsed_dict.get("education", []),
            gt.get("education", []),
        )
        aggregate_results["education_f1"].append(edu_metrics["f1"])

        # 4. Experience F1
        ext_exp = {e.get("company", "").strip() for e in parsed_dict.get("experience", []) if e.get("company")}
        gt_exp = {e.get("company", "").strip() for e in gt.get("experience", []) if e.get("company")}
        exp_metrics = compute_set_metrics(ext_exp, gt_exp)
        aggregate_results["experience_f1"].append(exp_metrics["f1"])

        # 5. Projects F1
        ext_proj = {p.get("title", "").strip() for p in parsed_dict.get("projects", []) if p.get("title")}
        gt_proj = {p.get("title", "").strip() for p in gt.get("projects", []) if p.get("title")}
        proj_metrics = compute_set_metrics(ext_proj, gt_proj)
        aggregate_results["projects_f1"].append(proj_metrics["f1"])

        # 6. Hallucination Rate
        all_extracted_entities: List[str] = list(ext_skills) + list(ext_exp) + list(ext_proj)
        h_rate = compute_hallucination_rate(all_extracted_entities, raw_text)
        aggregate_results["hallucination_rate"].append(h_rate)

        aggregate_results["per_sample_details"].append({
            "sample_id": sample_id,
            "profile_acc": round(sample_prof_acc, 4),
            "skills_f1": skills_metrics["f1"],
            "education_f1": edu_metrics["f1"],
            "experience_f1": exp_metrics["f1"],
            "projects_f1": proj_metrics["f1"],
            "hallucination_rate": h_rate,
        })

    def _avg(lst: List[float]) -> float:
        return round(sum(lst) / len(lst), 4) if lst else 0.0

    summary = {
        "num_samples": aggregate_results["num_samples"],
        "mean_profile_accuracy": _avg(aggregate_results["profile_accuracy"]),
        "mean_skills_precision": _avg(aggregate_results["skills_precision"]),
        "mean_skills_recall": _avg(aggregate_results["skills_recall"]),
        "mean_skills_f1": _avg(aggregate_results["skills_f1"]),
        "mean_education_f1": _avg(aggregate_results["education_f1"]),
        "mean_experience_f1": _avg(aggregate_results["experience_f1"]),
        "mean_projects_f1": _avg(aggregate_results["projects_f1"]),
        "mean_hallucination_rate": _avg(aggregate_results["hallucination_rate"]),
        "per_sample_details": aggregate_results["per_sample_details"],
    }
    return summary


def print_evaluation_report(summary: Dict[str, Any], detailed: bool = False) -> None:
    """Formats and prints the evaluation report."""
    print("\n" + "=" * 60)
    print("       NIYUKTI RESUME INTELLIGENCE EVALUATION BENCHMARK")
    print("=" * 60)
    print(f"  Benchmark Samples Evaluated:      {summary['num_samples']}")
    print(f"  Profile Field Accuracy:          {summary['mean_profile_accuracy'] * 100:.1f}%")
    print(f"  Skills Extraction Precision:     {summary['mean_skills_precision'] * 100:.1f}%")
    print(f"  Skills Extraction Recall:        {summary['mean_skills_recall'] * 100:.1f}%")
    print(f"  Skills Extraction F1 Score:      {summary['mean_skills_f1'] * 100:.1f}%")
    print(f"  Education Segmentation F1:       {summary['mean_education_f1'] * 100:.1f}%")
    print(f"  Experience Extraction F1:        {summary['mean_experience_f1'] * 100:.1f}%")
    print(f"  Projects Extraction F1:          {summary['mean_projects_f1'] * 100:.1f}%")
    print(f"  Hallucination Rate:              {summary['mean_hallucination_rate'] * 100:.2f}%")
    print("=" * 60)

    if detailed and summary.get("per_sample_details"):
        print("\nPer-Sample Details:")
        for s in summary["per_sample_details"]:
            print(
                f"  [{s['sample_id']}] Profile: {s['profile_acc']*100:.0f}% | "
                f"Skills F1: {s['skills_f1']:.2f} | Edu F1: {s['education_f1']:.2f} | "
                f"Exp F1: {s['experience_f1']:.2f} | Hallucination: {s['hallucination_rate']*100:.1f}%"
            )
        print("=" * 60 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Resume Parser Benchmark Evaluator")
    parser.add_argument("--dataset", type=str, default=None, help="Path to custom JSON dataset file")
    parser.add_argument("--detailed", action="store_true", help="Print per-sample detailed breakdowns")
    parser.add_argument("--json-out", type=str, default=None, help="Write metrics summary to JSON file")
    parser.add_argument(
        "--mode",
        type=str,
        default="LOCAL_FAST",
        choices=["LOCAL_FAST", "HYBRID_ACCURATE"],
        help="Orchestrator processing mode",
    )

    args = parser.parse_args()

    dataset_to_run = DEFAULT_BENCHMARK_DATASET
    if args.dataset:
        with open(args.dataset, "r", encoding="utf-8") as f:
            dataset_to_run = json.load(f)

    proc_mode = ProcessingMode.LOCAL_FAST if args.mode == "LOCAL_FAST" else ProcessingMode.HYBRID_ACCURATE
    results = evaluate_dataset(dataset_to_run, mode=proc_mode)
    print_evaluation_report(results, detailed=args.detailed)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Results exported to {args.json_out}")
