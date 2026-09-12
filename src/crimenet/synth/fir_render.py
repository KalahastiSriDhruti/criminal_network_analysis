from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date

from crimenet.schema.artifacts import FIRDocument, FIRRelation, NERSpan
from crimenet.schema.enums import CrimeType, Extractor

SECTIONS = {
    CrimeType.THEFT: ["BNS 303"],
    CrimeType.BURGLARY: ["BNS 305", "BNS 331"],
    CrimeType.ROBBERY: ["BNS 309"],
    CrimeType.NDPS: ["NDPS 20(b)(ii)"],
    CrimeType.CHEATING: ["BNS 318"],
    CrimeType.EXTORTION: ["BNS 308"],
    CrimeType.VEHICLE_THEFT: ["BNS 303"],
    CrimeType.HURT: ["BNS 115"],
}

INCIDENTS = {
    CrimeType.THEFT: "theft of cash and personal property",
    CrimeType.BURGLARY: "house-breaking and removal of stored goods",
    CrimeType.ROBBERY: "robbery by threat near the market road",
    CrimeType.NDPS: "possession and movement of a prohibited substance",
    CrimeType.CHEATING: "deception involving an online payment request",
    CrimeType.EXTORTION: "a demand for money accompanied by threats",
    CrimeType.VEHICLE_THEFT: "theft of a parked two-wheeler",
    CrimeType.HURT: "voluntarily causing hurt during an altercation",
}


@dataclass(frozen=True)
class RenderedFIR:
    document: FIRDocument
    spans: list[NERSpan]
    relations: list[FIRRelation]
    noise: list[dict[str, str]]


def _misspell(name: str, rng: random.Random) -> str:
    parts = name.split()
    target = parts[0]
    if len(target) > 4:
        index = rng.randrange(1, len(target) - 1)
        target = target[:index] + target[index + 1 :]
    parts[0] = target
    return " ".join(parts)


def render_fir(
    *,
    fir_id: str,
    incident_date: date,
    station: str,
    subject_name: str,
    subject_phone: str,
    vehicle_plate: str,
    crime_type: CrimeType,
    rng: random.Random,
) -> RenderedFIR:
    noise: list[dict[str, str]] = []
    shown_name = subject_name
    shown_phone = subject_phone
    shown_plate = vehicle_plate
    if rng.random() < 0.15:
        shown_name = _misspell(subject_name, rng)
        noise.append({"field": "name", "original": subject_name, "rendered": shown_name})
    if rng.random() < 0.10:
        drop = rng.randrange(len(subject_phone))
        shown_phone = subject_phone[:drop] + subject_phone[drop + 1 :]
        noise.append({"field": "phone", "original": subject_phone, "rendered": shown_phone})
    if rng.random() < 0.20:
        shown_plate = "Unknown"
        noise.append({"field": "vehicle_plate", "original": vehicle_plate, "rendered": "omitted"})

    plate_sentence = (
        "No registration number could be read from the available view."
        if shown_plate == "Unknown"
        else f"A vehicle bearing registration {shown_plate} was noted near the location."
    )
    text = (
        f"On {incident_date.strftime('%d %B %Y')}, the informant attended {station} Police Station "
        f"and reported {INCIDENTS[crime_type]}. During preliminary enquiry, the name {shown_name} "
        f"and contact number {shown_phone} appeared in the records supplied by the informant. "
        f"{plate_sentence} The information is recorded for investigation under "
        f"{', '.join(SECTIONS[crime_type])}. This entry records the statement as received; "
        "the identity and role of each person require independent verification."
    )
    document = FIRDocument(
        fir_id=fir_id,
        station=station,
        date=incident_date,
        text=text,
        crime_type_hint=crime_type,
        ipc_sections_raw=SECTIONS[crime_type],
    )
    spans: list[NERSpan] = []
    for value, label in ((shown_name, "PERSON"), (shown_phone, "PHONE")):
        start = text.index(value)
        spans.append(
            NERSpan(
                fir_id=fir_id,
                start=start,
                end=start + len(value),
                text=value,
                label=label,
                score=1.0,
                extractor=Extractor.RULE,
            )
        )
    if shown_plate != "Unknown":
        start = text.index(shown_plate)
        spans.append(
            NERSpan(
                fir_id=fir_id,
                start=start,
                end=start + len(shown_plate),
                text=shown_plate,
                label="VEHICLE",
                score=1.0,
                extractor=Extractor.RULE,
            )
        )
    person_span = spans[0]
    phone_span = spans[1]
    relations = [
        FIRRelation(
            fir_id=fir_id,
            head_mention=f"{fir_id}:PERSON:{person_span.start}",
            tail_mention=f"{fir_id}:PHONE:{phone_span.start}",
            relation="USES_PHONE",
            confidence=1.0,
            evidence_span=(person_span.start, phone_span.end),
        )
    ]
    return RenderedFIR(document=document, spans=spans, relations=relations, noise=noise)

