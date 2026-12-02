"""
src/ai package
Selective LLM repair, structured patching, and validation engine.
"""

from src.ai.repair_planner import RepairPlanner, RepairRequest, RepairTarget
from src.ai.openai_repair_client import (
    EntityPatch,
    FieldPatch,
    GeminiRepairClient,
    OpenAIRepairClient,
    RepairResponse,
)
from src.ai.repair_validator import RepairValidator
from src.ai.patch_applier import apply_patches

__all__ = [
    "RepairPlanner",
    "RepairTarget",
    "RepairRequest",
    "FieldPatch",
    "EntityPatch",
    "RepairResponse",
    "OpenAIRepairClient",
    "GeminiRepairClient",
    "RepairValidator",
    "apply_patches",
]
