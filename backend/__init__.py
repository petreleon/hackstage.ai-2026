"""Backend package for PaperSynthesia individual per-key CV tracking and live streaming."""

from .individual_key_tracker import (
    IndividualKeyHit,
    IndividualKeysResult,
    IndividualKeyTracker,
    TrackedKeyPolygon,
)

__all__ = [
    "IndividualKeyHit",
    "IndividualKeysResult",
    "IndividualKeyTracker",
    "TrackedKeyPolygon",
]
