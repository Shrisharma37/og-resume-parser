"""
src/parsers/knowledge_base.py
Central loader for the structured resume parser knowledge base JSON.
Cached in memory at import time so deterministic parsers execute with zero runtime I/O.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

_KB_PATH = Path(__file__).resolve().parent / "resume_parser_knowledge_base.json"


@lru_cache(maxsize=1)
def load_knowledge_base() -> Dict[str, Any]:
    """Load and cache the resume parser knowledge base JSON."""
    with _KB_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)
