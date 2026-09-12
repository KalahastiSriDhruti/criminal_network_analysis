from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from crimenet.schema.artifacts import NERSpan
from crimenet.schema.enums import Extractor

INDIAN_STATE_CODES = frozenset(
    {
        "AN",
        "AP",
        "AR",
        "AS",
        "BR",
        "CG",
        "CH",
        "DD",
        "DL",
        "DN",
        "GA",
        "GJ",
        "HP",
        "HR",
        "JH",
        "JK",
        "KA",
        "KL",
        "LA",
        "LD",
        "MH",
        "ML",
        "MN",
        "MP",
        "MZ",
        "NL",
        "OD",
        "PB",
        "PY",
        "RJ",
        "SK",
        "TN",
        "TR",
        "TS",
        "UK",
        "UP",
        "WB",
    }
)

MSISDN_RE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)")
AADHAAR_RE = re.compile(r"(?<!\d)\d{4}[ -]?\d{4}[ -]?\d{4}(?!\d)")
PLATE_RE = re.compile(r"(?<![A-Z0-9])([A-Z]{2})[\s-]?(\d{1,2})[\s-]?([A-Z]{1,3})[\s-]?(\d{4})(?![A-Z0-9])", re.IGNORECASE)
BH_PLATE_RE = re.compile(r"(?<![A-Z0-9])(\d{2})[\s-]?BH[\s-]?(\d{4})[\s-]?([A-Z]{1,2})(?![A-Z0-9])", re.IGNORECASE)
IFSC_RE = re.compile(r"(?<![A-Z0-9])[A-Z]{4}0[A-Z0-9]{6}(?![A-Z0-9])", re.IGNORECASE)
ACCOUNT_RE = re.compile(r"(?i)\b(?:account|a/c|acct)(?:\s+(?:number|no\.?))?\s*[:=-]?\s*(\d{9,18})\b")
NUMERIC_AMOUNT_RE = re.compile(r"(?i)(?:₹|rs\.?|inr)\s*([0-9][0-9,]*(?:\.\d{1,2})?)")
WORD_AMOUNT_RE = re.compile(
    r"(?i)\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|fifty|hundred|[0-9]+(?:\.[0-9]+)?)\s+(thousand|lakh|lac|crore)s?\b"
)
PROVISION_TOKEN = r"[0-9]{1,3}[A-Z]?(?:\([a-z0-9]+\))*"
SECTION_RE = re.compile(
    r"(?i)\b(?:(BNS|IPC|NDPS)\s*)?(?:section(?:s)?|sec\.?|u/s)\s*"
    rf"({PROVISION_TOKEN}(?:\s*(?:,|and|r/w)\s*{PROVISION_TOKEN})*)"
    r"(?:\s+(BNS|IPC|NDPS))?"
)
BARE_SECTION_RE = re.compile(
    rf"(?i)\b(BNS|IPC|NDPS)\s+({PROVISION_TOKEN})(?![A-Z0-9(])"
)

WORD_NUMBERS = {
    "one": Decimal(1),
    "two": Decimal(2),
    "three": Decimal(3),
    "four": Decimal(4),
    "five": Decimal(5),
    "six": Decimal(6),
    "seven": Decimal(7),
    "eight": Decimal(8),
    "nine": Decimal(9),
    "ten": Decimal(10),
    "eleven": Decimal(11),
    "twelve": Decimal(12),
    "fifteen": Decimal(15),
    "twenty": Decimal(20),
    "thirty": Decimal(30),
    "forty": Decimal(40),
    "fifty": Decimal(50),
    "hundred": Decimal(100),
}
UNIT_MULTIPLIERS = {
    "thousand": Decimal(1_000),
    "lakh": Decimal(100_000),
    "lac": Decimal(100_000),
    "crore": Decimal(10_000_000),
}


@dataclass(frozen=True)
class RuleHit:
    start: int
    end: int
    text: str
    label: str
    normalised: str

    def as_span(self, fir_id: str) -> NERSpan:
        return NERSpan(
            fir_id=fir_id,
            start=self.start,
            end=self.end,
            text=self.text,
            label=self.label,
            score=1.0,
            extractor=Extractor.RULE,
        )


def _normalise_phone(text: str) -> str:
    digits = re.sub(r"\D", "", text)
    return "+91" + digits[-10:]


def _amount_to_paise(number: str, unit: str | None = None) -> str:
    raw = number.lower().replace(",", "")
    try:
        value = WORD_NUMBERS[raw] if raw in WORD_NUMBERS else Decimal(raw)
    except InvalidOperation as exc:
        raise ValueError(f"invalid amount: {number}") from exc
    if unit:
        value *= UNIT_MULTIPLIERS[unit.lower()]
    return str(int(value * 100))


def extract_rule_hits(text: str) -> list[RuleHit]:
    hits: list[RuleHit] = []
    aadhaar_ranges = [(match.start(), match.end()) for match in AADHAAR_RE.finditer(text)]

    for match in MSISDN_RE.finditer(text):
        if any(match.start() >= start and match.end() <= end for start, end in aadhaar_ranges):
            continue
        hits.append(
            RuleHit(match.start(), match.end(), match.group(), "PHONE", _normalise_phone(match.group()))
        )

    for match in PLATE_RE.finditer(text):
        state = match.group(1).upper()
        if state not in INDIAN_STATE_CODES:
            continue
        normalised = f"{state}-{int(match.group(2)):02d}-{match.group(3).upper()}-{match.group(4)}"
        hits.append(RuleHit(match.start(), match.end(), match.group(), "VEHICLE", normalised))
    for match in BH_PLATE_RE.finditer(text):
        normalised = f"{match.group(1)}-BH-{match.group(2)}-{match.group(3).upper()}"
        hits.append(RuleHit(match.start(), match.end(), match.group(), "VEHICLE", normalised))

    for match in NUMERIC_AMOUNT_RE.finditer(text):
        hits.append(
            RuleHit(
                match.start(),
                match.end(),
                match.group(),
                "AMOUNT",
                _amount_to_paise(match.group(1)),
            )
        )
    for match in WORD_AMOUNT_RE.finditer(text):
        hits.append(
            RuleHit(
                match.start(),
                match.end(),
                match.group(),
                "AMOUNT",
                _amount_to_paise(match.group(1), match.group(2)),
            )
        )

    for match in SECTION_RE.finditer(text):
        code = (match.group(1) or match.group(3) or "UNKNOWN").upper()
        normalised = re.sub(r"\s+", " ", match.group(2).upper()).replace("R/W", "r/w")
        hits.append(
            RuleHit(match.start(), match.end(), match.group(), "PROVISION", f"{code} {normalised}")
        )
    for match in BARE_SECTION_RE.finditer(text):
        hits.append(
            RuleHit(
                match.start(),
                match.end(),
                match.group(),
                "PROVISION",
                f"{match.group(1).upper()} {match.group(2).upper()}",
            )
        )

    for match in IFSC_RE.finditer(text):
        hits.append(RuleHit(match.start(), match.end(), match.group(), "IFSC", match.group().upper()))
    for match in ACCOUNT_RE.finditer(text):
        start, end = match.span(1)
        hits.append(RuleHit(start, end, match.group(1), "ACCOUNT", match.group(1)))

    unique_hits = {
        (hit.start, hit.end, hit.label, hit.normalised): hit
        for hit in hits
    }
    return sorted(unique_hits.values(), key=lambda hit: (hit.start, hit.end, hit.label))


def extract_rule_spans(fir_id: str, text: str) -> list[NERSpan]:
    return [hit.as_span(fir_id) for hit in extract_rule_hits(text)]
