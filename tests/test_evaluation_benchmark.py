"""
tests/test_evaluation_benchmark.py
Unit tests verifying precision, recall, F1, and hallucination rate calculations
in the evaluation benchmark harness.
"""

import pytest

from scripts.evaluate_accuracy import (
    DEFAULT_BENCHMARK_DATASET,
    compute_education_metrics,
    compute_field_accuracy,
    compute_hallucination_rate,
    compute_set_metrics,
    evaluate_dataset,
)
from src.orchestrator import ProcessingMode


def test_compute_set_metrics_exact_match():
    """Identical sets should yield 1.0 for precision, recall, and F1."""
    s1 = {"Python", "FastAPI", "Docker"}
    s2 = {"python", "fastapi", "docker"}
    res = compute_set_metrics(s1, s2)
    assert res["precision"] == 1.0
    assert res["recall"] == 1.0
    assert res["f1"] == 1.0


def test_compute_set_metrics_disjoint():
    """Completely disjoint sets should yield 0.0."""
    s1 = {"Python", "Django"}
    s2 = {"Java", "Spring"}
    res = compute_set_metrics(s1, s2)
    assert res["precision"] == 0.0
    assert res["recall"] == 0.0
    assert res["f1"] == 0.0


def test_compute_set_metrics_partial():
    """Partial overlap should calculate correct proportions."""
    ext = {"Python", "Go", "Docker"}
    gt = {"Python", "Rust"}
    # TP = 1 (Python)
    # Precision = 1 / 3 = 0.3333
    # Recall = 1 / 2 = 0.5
    # F1 = 2 * (1/3 * 1/2) / (1/3 + 1/2) = 2 * (1/6) / (5/6) = 2/5 = 0.4
    res = compute_set_metrics(ext, gt)
    assert abs(res["precision"] - 0.3333) < 0.001
    assert abs(res["recall"] - 0.5) < 0.001
    assert abs(res["f1"] - 0.4) < 0.001


def test_compute_field_accuracy():
    """Punctuation differences and casing should match successfully."""
    assert compute_field_accuracy("Alex Mercer", "alex mercer") == 1.0
    assert compute_field_accuracy("+1-555-0199", "555-0199") == 1.0
    assert compute_field_accuracy("San Francisco, CA", "San Francisco") == 1.0
    assert compute_field_accuracy("New York", "Los Angeles") == 0.0
    assert compute_field_accuracy(None, None) == 1.0
    assert compute_field_accuracy("Jane", None) == 0.0


def test_compute_hallucination_rate():
    """Entities not present verbatim in source text must be flagged as hallucinations."""
    source_text = "Experienced with Python, Django, and PostgreSQL database."

    # Zero hallucination: all present in text
    clean_entities = ["Python", "Django", "PostgreSQL"]
    assert compute_hallucination_rate(clean_entities, source_text) == 0.0

    # Hallucination present: "Kubernetes" and "AWS" are NOT in source text
    hallucinated_entities = ["Python", "Kubernetes", "AWS"]
    # 2 out of 3 missing -> 2/3 = 0.6667
    rate = compute_hallucination_rate(hallucinated_entities, source_text)
    assert abs(rate - 0.6667) < 0.001


def test_compute_education_metrics():
    """Tests degree acronym normalization and institution overlap."""
    extracted = [
        {
            "institution": "University of California",
            "degree": "B.S",
            "field_of_study": "Computer Science",
        }
    ]
    gt = [
        {
            "institution": "University of California, Berkeley",
            "degree": "B.S. in Computer Science",
        }
    ]
    res = compute_education_metrics(extracted, gt)
    assert res["precision"] == 1.0
    assert res["recall"] == 1.0
    assert res["f1"] == 1.0


def test_evaluate_dataset_end_to_end():
    """Verifies that running evaluate_dataset on the default benchmark returns high accuracy."""
    summary = evaluate_dataset(DEFAULT_BENCHMARK_DATASET, mode=ProcessingMode.LOCAL_FAST)

    assert summary["num_samples"] == 3
    assert summary["mean_profile_accuracy"] >= 0.95
    assert summary["mean_skills_precision"] >= 0.90
    assert summary["mean_skills_f1"] >= 0.80
    assert summary["mean_hallucination_rate"] == 0.0
    assert len(summary["per_sample_details"]) == 3
