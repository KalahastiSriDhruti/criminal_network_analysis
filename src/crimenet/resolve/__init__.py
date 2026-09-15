"""Explainable entity resolution primitives.

The package is inference-safe: it operates only on source records and never imports
synthetic generation or hidden-truth modules.
"""

from .cluster import ResolutionResult, resolve_records
from .model import DEFAULT_MODEL, LinearResolutionModel
from .records import IdentityRecord

__all__ = [
    "DEFAULT_MODEL",
    "IdentityRecord",
    "LinearResolutionModel",
    "ResolutionResult",
    "resolve_records",
]
