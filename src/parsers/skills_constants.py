"""
Canonical taxonomy and alias mappings for technical skills parsing.
Loaded once from the knowledge base JSON for O(1) lookup performance.
"""

from __future__ import annotations

from typing import Dict, List, Set

from src.parsers.knowledge_base import load_knowledge_base

_KB = load_knowledge_base()
_SKILLS_KB = _KB.get("skills_knowledge_base", {})

# Canonical display representation by normalized lowercase lookup key
CANONICAL_SKILL_MAP: Dict[str, str] = dict(_SKILLS_KB.get("canonical_map", {}))

# Explicit categories mapped to canonical representations
SKILL_TAXONOMY: Dict[str, Set[str]] = {
    category: set(skills)
    for category, skills in _SKILLS_KB.get("taxonomy", {}).items()
}

# Short/ambiguous tokens requiring exact uppercase or context verification
STRICT_CASE_TOKENS: Dict[str, str] = dict(_SKILLS_KB.get("strict_case_tokens", {}))

# Company/prose phrases containing skill-like words that must be masked
AMBIGUOUS_PHRASES: List[str] = list(_SKILLS_KB.get("ambiguous_company_or_prose_phrases", []))
