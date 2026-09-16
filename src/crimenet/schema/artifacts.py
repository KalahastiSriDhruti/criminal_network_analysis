from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import Field, model_validator

from .base import ArtifactModel, UTCStamped
from .enums import UNKNOWN, CrimeType, Extractor, PlateStatus, Provenance, ReviewState, RiskLabel


class RunManifest(ArtifactModel):
    schema_version: Literal["1.0"] = "1.0"
    run_id: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}_r\d{2}_[a-z0-9]{2,8}$")
    git_sha: str
    notebook: str
    started_at: datetime
    package_versions: dict[str, str]
    params: dict[str, Any]


class CovertEdge(ArtifactModel):
    network: str
    layer: str
    src: str
    dst: str
    weight: float = Field(gt=0)
    phase: int = Field(ge=1)


class FIRDocument(ArtifactModel):
    fir_id: str
    station: str
    date: date
    text: str = Field(min_length=80)
    crime_type_hint: CrimeType
    ipc_sections_raw: list[str] = Field(min_length=1)


class NERSpan(ArtifactModel):
    fir_id: str
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    text: str
    label: str
    score: float = Field(ge=0, le=1)
    extractor: Extractor

    @model_validator(mode="after")
    def end_after_start(self) -> NERSpan:
        if self.end <= self.start:
            raise ValueError("span end must be greater than start")
        return self


class FIRMention(ArtifactModel):
    mention_id: str
    fir_id: str
    type: str
    surface: str
    normalised: str
    span: tuple[int, int]
    confidence: float = Field(ge=0, le=1)
    source_ref: str = Field(pattern=r"^[^#]+#[^:]+:\d+-\d+$")


class FIRRelation(ArtifactModel):
    fir_id: str
    head_mention: str
    tail_mention: str
    relation: str
    confidence: float = Field(ge=0, le=1)
    evidence_span: tuple[int, int]


class FIRMeta(ArtifactModel):
    fir_id: str
    crime_type: CrimeType
    ipc_sections: list[str]
    mo_embedding_ref: str


class CallRecord(UTCStamped):
    call_id: str
    caller_msisdn: str
    callee_msisdn: str
    duration_s: int = Field(ge=0)
    tower_id: str
    imei: str


class TransactionRecord(UTCStamped):
    txn_id: str
    src_account: str
    dst_account: str
    amount_inr: float = Field(gt=0)
    channel: str
    saml_typology: str
    is_flagged: bool


class IdentityRegistryRecord(ArtifactModel):
    """Operational phone/account linkage with no protected or hidden-truth fields."""

    registry_id: str
    phones: list[str] = Field(min_length=1)
    accounts: list[str] = Field(min_length=1)
    source_ref: str = Field(pattern=r"^[^#]+#[^#]+$")


class SightingRecord(UTCStamped):
    sighting_id: str
    camera_id: str
    crop_path: str
    plate_read: str = UNKNOWN
    plate_conf: float = Field(ge=0, le=1)
    plate_status: PlateStatus
    vehicle_id: str


class MergeEvidence(ArtifactModel):
    feature: str
    value: float = Field(ge=0, le=1)
    source_refs: list[str] = Field(min_length=1)


class ERCluster(ArtifactModel):
    canonical_id: str
    member_refs: list[str] = Field(min_length=1)
    merge_evidence: list[MergeEvidence]
    confidence: float = Field(ge=0, le=1)
    review_state: ReviewState


class MetricRow(ArtifactModel):
    node_id: str
    degree: float = Field(ge=0)
    betweenness: float = Field(ge=0)
    eigenvector: float = Field(ge=0)
    pagerank: float = Field(ge=0)
    kpp_neg: float = Field(ge=0)
    community: str
    bridge: bool


class AnomalyRecord(ArtifactModel):
    anomaly_id: str
    detector: str
    subjects: list[str] = Field(min_length=1)
    window: str
    statistic: dict[str, float | int | str]
    threshold: dict[str, float | int | str]
    source_refs: list[str] = Field(min_length=1)


class RiskContribution(ArtifactModel):
    feature: str
    raw_value: float | int | str
    points: int = Field(ge=0)
    source_refs: list[str] = Field(min_length=1)


class EvidenceItem(ArtifactModel):
    template_id: str
    facts: dict[str, Any]
    source_refs: list[str] = Field(min_length=1)
    points: int = Field(ge=0)
    confidence: float = Field(ge=0, le=1)
    provenance: Provenance


class EvidencePath(ArtifactModel):
    to: str
    hops: int = Field(ge=1)
    via: list[str] = Field(min_length=1)
    refs: list[str] = Field(min_length=1)


class RiskAssessment(ArtifactModel):
    person_id: str
    label: RiskLabel
    score: int = Field(ge=0, le=100)
    n_source_types: int = Field(ge=2)
    contributions: list[RiskContribution] = Field(min_length=2)
    evidence: list[EvidenceItem] = Field(min_length=2)
    paths: list[EvidencePath]
    narrative: str
    disclaimer: Literal["Prioritisation only. Not a determination of guilt."]


class EvaluationMetric(ArtifactModel):
    stage: str
    metric: str
    target: float
    achieved: float
    passed: bool
    reason: str = UNKNOWN


class EvaluationLedger(ArtifactModel):
    run_id: str
    generated_at: datetime
    metrics: list[EvaluationMetric] = Field(min_length=1)
