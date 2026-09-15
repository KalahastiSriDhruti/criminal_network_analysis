from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum

from .features import FEATURE_NAMES, PairFeatures


class DecisionBand(StrEnum):
    AUTO_MERGE = "auto_merge"
    REVIEW = "review"
    NO_MERGE = "no_merge"


DEFAULT_COEFFICIENTS = {
    "exact_msisdn_match": 6.0,
    "msisdn_edit_distance_1": 1.2,
    "plate_match": 6.0,
    "name_jaro_winkler": 3.0,
    "name_token_set_ratio": 1.8,
    "surname_match": 1.5,
    "alias_overlap": 2.0,
    "same_fir": -2.0,
    "shared_phone": 5.0,
    "shared_account": 5.0,
    "shared_vehicle": 5.0,
    "context_cosine": 1.2,
    "temporal_compatibility": 0.4,
    "district_match": 0.8,
}


@dataclass(frozen=True)
class LinearResolutionModel:
    """Transparent logistic model; coefficients are suitable for UI explanations."""

    coefficients: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_COEFFICIENTS))
    intercept: float = -6.0
    auto_merge_threshold: float = 0.92
    review_threshold: float = 0.55

    def __post_init__(self) -> None:
        if set(self.coefficients) != set(FEATURE_NAMES):
            raise ValueError("model coefficients must cover the canonical 14 features")
        if not 0 < self.review_threshold < self.auto_merge_threshold < 1:
            raise ValueError("decision thresholds must satisfy 0 < review < auto < 1")

    def score(self, features: PairFeatures) -> float:
        logit = self.intercept + sum(
            self.coefficients[name] * features.values[name] for name in FEATURE_NAMES
        )
        if logit >= 0:
            return 1 / (1 + math.exp(-logit))
        exp_logit = math.exp(logit)
        return exp_logit / (1 + exp_logit)

    def decision(self, probability: float) -> DecisionBand:
        if probability >= self.auto_merge_threshold:
            return DecisionBand.AUTO_MERGE
        if probability >= self.review_threshold:
            return DecisionBand.REVIEW
        return DecisionBand.NO_MERGE


DEFAULT_MODEL = LinearResolutionModel()
