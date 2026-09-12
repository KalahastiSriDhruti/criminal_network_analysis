from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import Field

from .base import ArtifactModel
from .enums import UNKNOWN, EdgeType, Provenance


class EdgeRecord(ArtifactModel):
    src: str = Field(min_length=1)
    dst: str = Field(min_length=1)
    type: EdgeType
    ts: datetime | str = UNKNOWN
    weight: float = Field(gt=0)
    attrs: dict[str, Any]
    source_refs: list[str] = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)
    provenance: Provenance

