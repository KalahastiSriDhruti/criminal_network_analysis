from enum import StrEnum

UNKNOWN = "Unknown"


class RiskLabel(StrEnum):
    POTENTIAL_SUSPECT = "Potential Suspect"
    INSUFFICIENT_EVIDENCE = "Insufficient evidence"


class EntityType(StrEnum):
    PERSON = "Person"
    PHONE = "Phone"
    ACCOUNT = "Account"
    VEHICLE = "Vehicle"
    LOCATION = "Location"
    ORGANISATION = "Organisation"
    CAMERA = "Camera"
    FIR = "FIR"


class EdgeType(StrEnum):
    CALLED = "CALLED"
    TRANSACTED_WITH = "TRANSACTED_WITH"
    CO_LOCATED = "CO_LOCATED"
    ASSOCIATED_WITH = "ASSOCIATED_WITH"
    MENTIONED_IN = "MENTIONED_IN"
    OWNS = "OWNS"
    OBSERVED_AT = "OBSERVED_AT"
    USES = "USES"
    MEMBER_OF = "MEMBER_OF"


class Provenance(StrEnum):
    BENCHMARK = "benchmark"
    EXTRACTED = "extracted"
    INFERRED = "inferred"
    UNKNOWN = "unknown"


class ReviewState(StrEnum):
    PENDING = "pending"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    SKIPPED = "skipped"


class PlateStatus(StrEnum):
    READ = "read"
    UNREADABLE = "unreadable"
    NOT_VISIBLE = "not_visible"
    UNKNOWN = "unknown"


class Extractor(StrEnum):
    INLEGALNER = "inlegalner"
    RULE = "rule"
    FINETUNED = "finetuned"


class CrimeType(StrEnum):
    THEFT = "theft"
    BURGLARY = "burglary"
    ROBBERY = "robbery"
    NDPS = "ndps"
    CHEATING = "cheating"
    EXTORTION = "extortion"
    VEHICLE_THEFT = "vehicle_theft"
    HURT = "hurt"
