"""Deterministic cross-region salvage feature folding and ranking weight package."""

from .contracts import (
    RankedLotResult,
    SalvageFoldResult,
    ShardFoldPartial,
    ShardRuleMismatchError,
)
from .service import SalvageShardFolder

__all__ = [
    "RankedLotResult",
    "SalvageFoldResult",
    "SalvageShardFolder",
    "ShardFoldPartial",
    "ShardRuleMismatchError",
]
