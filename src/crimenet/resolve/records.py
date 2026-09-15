from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from .normalise import (
    normalise_district,
    normalise_identifier,
    normalise_name,
    normalise_phone,
    normalise_plate,
)


@dataclass(frozen=True)
class IdentityRecord:
    """One source-level person reference presented to entity resolution."""

    ref_id: str
    source_ref: str
    surface_name: str
    fir_id: str = ""
    party_key: str = ""
    phones: tuple[str, ...] = ()
    primary_phone: str = ""
    accounts: tuple[str, ...] = ()
    vehicles: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    district: str = ""
    context_embedding: tuple[float, ...] = ()
    observed_at: datetime | None = None
    metadata: dict[str, str] = field(default_factory=dict, compare=False, hash=False)

    @property
    def normalised_name(self) -> str:
        return normalise_name(self.surface_name)

    @property
    def normalised_aliases(self) -> frozenset[str]:
        return frozenset(filter(None, (normalise_name(alias) for alias in self.aliases)))

    @property
    def normalised_phones(self) -> frozenset[str]:
        values = (*self.phones, self.primary_phone)
        return frozenset(filter(None, (normalise_phone(value) for value in values)))

    @property
    def normalised_primary_phone(self) -> str:
        return normalise_phone(self.primary_phone)

    @property
    def normalised_accounts(self) -> frozenset[str]:
        return frozenset(filter(None, (normalise_identifier(value) for value in self.accounts)))

    @property
    def normalised_vehicles(self) -> frozenset[str]:
        return frozenset(filter(None, (normalise_plate(value) for value in self.vehicles)))

    @property
    def normalised_district(self) -> str:
        return normalise_district(self.district)
