"""
src/validation/__init__.py
Multi-layer validation framework (structural, field-level, semantic, and provenance).
"""

from src.validation.resume_validator import (
    FieldProvenance,
    ValidationIssue,
    ValidationReport,
    validate_fields,
    validate_resume,
    validate_semantic,
    validate_structural,
)

__all__ = [
    "FieldProvenance",
    "ValidationIssue",
    "ValidationReport",
    "validate_structural",
    "validate_fields",
    "validate_semantic",
    "validate_resume",
]
