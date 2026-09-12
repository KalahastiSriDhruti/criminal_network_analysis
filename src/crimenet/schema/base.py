from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, model_validator


def _assert_complete(value: Any, path: str = "record") -> None:
    if value is None:
        raise ValueError(f"{path} may not be null; use the Unknown sentinel")
    if isinstance(value, str) and not value.strip():
        raise ValueError(f"{path} may not be empty; use the Unknown sentinel")
    if isinstance(value, dict):
        for key, item in value.items():
            _assert_complete(key, f"{path}.key")
            _assert_complete(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple, set)):
        for index, item in enumerate(value):
            _assert_complete(item, f"{path}[{index}]")


class ArtifactModel(BaseModel):
    model_config = ConfigDict(extra="forbid", use_enum_values=True)

    @model_validator(mode="after")
    def output_is_explicit(self) -> ArtifactModel:
        _assert_complete(self.model_dump(mode="python"))
        return self


class UTCStamped(ArtifactModel):
    ts: datetime

    @model_validator(mode="after")
    def timestamp_is_timezone_aware(self) -> UTCStamped:
        if self.ts.tzinfo is None:
            raise ValueError("timestamps must include a timezone")
        return self

