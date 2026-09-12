from __future__ import annotations

from typing import Any

from pydantic import Field

from .base import ArtifactModel
from .enums import EntityType, Provenance


class NodeRecord(ArtifactModel):
    node_id: str = Field(min_length=1)
    label: EntityType
    attrs: dict[str, Any]
    provenance: Provenance
    confidence: float = Field(ge=0, le=1)

