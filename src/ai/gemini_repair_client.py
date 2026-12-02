"""
src/ai/gemini_repair_client.py
Backward-compatibility shim re-exporting OpenAIRepairClient and patch schemas.
"""

from src.ai.openai_repair_client import (
    DEFAULT_OPENAI_MODEL,
    OPENAI_AVAILABLE,
    EntityPatch,
    FieldPatch,
    GeminiRepairClient,
    OpenAIRepairClient,
    RepairResponse,
    UnresolvedItem,
)

__all__ = [
    "DEFAULT_OPENAI_MODEL",
    "OPENAI_AVAILABLE",
    "FieldPatch",
    "EntityPatch",
    "UnresolvedItem",
    "RepairResponse",
    "OpenAIRepairClient",
    "GeminiRepairClient",
]
