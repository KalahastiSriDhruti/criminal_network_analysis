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

STATUTES = {
    CrimeType.NDPS: "Narcotic Drugs and Psychotropic Substances Act",
}
DEFAULT_STATUTE = "Bharatiya Nyaya Sanhita"

# Five independently worded incident variants per crime type. They are wrapped in
# five register-style narrative frames below, giving every crime type 5 templates.
INCIDENT_DETAILS = {
    CrimeType.THEFT: (
        "cash and a mobile handset were removed from an unattended bag at the bus stand",
        "personal property kept near the shop counter was found missing after closing time",
        "a wallet was taken from the complainant during the evening market rush",
        "stored electrical goods were removed without the owner's consent",
        "cash kept in a locked office drawer was discovered missing in the morning",
    ),
    CrimeType.BURGLARY: (
        "the rear door of a dwelling was forced and stored jewellery was removed",
        "a shutter lock was broken during the night and cartons were taken from the premises",
        "entry was gained through a window and household articles were carried away",
        "a warehouse padlock was cut and sealed stock was removed",
        "the complainant returned to find the residence open and valuables missing",
    ),
    CrimeType.ROBBERY: (
        "the complainant was threatened near the market road and made to hand over cash",
        "two persons restrained the informant and took a phone and purse",
        "property was taken by show of force beside the service lane",
        "the informant was intercepted and dispossessed of a bag after a threat",
        "cash was taken from the counter after the staff were intimidated",
    ),
    CrimeType.NDPS: (
        "a packet suspected to contain a prohibited substance was recovered during checking",
        "sealed pouches of suspected contraband were found during a lawful search",
        "the movement of a bag containing suspected narcotic material was reported",
        "substance packets were recovered and secured for weighing and forensic examination",
        "information about possession of suspected contraband was reduced to writing",
    ),
    CrimeType.CHEATING: (
        "money was induced through a false online payment request and misleading representation",
        "the complainant transferred funds after relying on a fraudulent customer-care message",
        "an advance was collected on a promise to supply goods that were never delivered",
        "account credentials were obtained by deception and an unauthorised transfer followed",
        "the informant was persuaded to pay into an account using a fabricated identity",
    ),
    CrimeType.EXTORTION: (
        "money was demanded with a threat of harm if payment was not made",
        "repeated calls demanded payment and threatened damage to the complainant's business",
        "the informant was compelled to arrange cash after an intimidation message",
        "a demand for protection money was accompanied by threats to family members",
        "payment was sought under threat of publishing private information",
    ),
    CrimeType.VEHICLE_THEFT: (
        "a parked two-wheeler was missing from outside the residence when the owner returned",
        "a motorcycle secured near the station approach road was removed without consent",
        "the complainant found the parking lock broken and the scooter absent",
        "a vehicle left in the market parking area could not be found after closing time",
        "the owner reported that the parked vehicle had been taken during the night",
    ),
    CrimeType.HURT: (
        "hurt was caused during an altercation after a verbal dispute",
        "the complainant sustained injuries when struck during a quarrel",
        "an argument near the premises escalated and bodily injury was caused",
        "the informant reported being assaulted after objecting to abusive conduct",
        "a dispute over payment resulted in an assault requiring medical attention",
    ),
}

NARRATIVE_FRAMES = (
    (
        "On {date}, the informant appeared at {station} Police Station and stated that {detail}. "
        'The complainant stated, "I request that the matter be enquired into and lawful action be taken." '
    ),
    (
        "A written complaint was received at {station} Police Station on {date}. It records that "
        "{detail}. The complainant affirmed the facts and requested registration of the information. "
    ),
    (
        "Today, {date}, the duty officer at {station} Police Station reduced the oral information to "
        "writing. The informant reported that {detail}. The statement was read over and admitted correct. "
    ),
    (
        "The complainant attended {station} Police Station on {date} and presented a signed statement. "
        "According to that statement, {detail}. The complainant sought investigation of the occurrence. "
    ),
    (
        "At {station} Police Station, information concerning an incident dated {date} was entered in the "
        "station record. The complainant stated that {detail} and requested action according to law. "
    ),
)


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
    else:
        target = target + target[-1]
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
    template_index: int | None = None,
    noise_kinds: frozenset[str] | None = None,
    alias: str | None = None,
    occurrence_area: str = "Market Yard",
    amount_inr: int = 25_000,
) -> RenderedFIR:
    """Render one FIR and its exact gold spans.

    ``noise_kinds`` lets the world builder allocate exact, seeded corruption rates.
    Omitting it preserves probabilistic standalone use.
    """

    if noise_kinds is None:
        selected = {
            kind
            for kind, rate in (("name", 0.15), ("phone", 0.10), ("vehicle_plate", 0.20))
            if rng.random() < rate
        }
    else:
        selected = set(noise_kinds)

    noise: list[dict[str, str]] = []
    shown_name = subject_name
    if "alias" in selected and alias:
        shown_name = alias
        noise.append(
            {"kind": "alias", "field": "name", "original": subject_name, "rendered": shown_name}
        )
    if "name" in selected or "two_spelling" in selected:
        before = shown_name
        shown_name = _misspell(shown_name, rng)
        noise.append(
            {
                "kind": "two_spelling" if "two_spelling" in selected else "name_misspelling",
                "field": "name",
                "original": before,
                "rendered": shown_name,
            }
        )

    shown_phone = subject_phone
    if "phone" in selected:
        drop = rng.randrange(len(subject_phone))
        shown_phone = subject_phone[:drop] + subject_phone[drop + 1 :]
        noise.append(
            {
                "kind": "phone_digit_dropped",
                "field": "phone",
                "original": subject_phone,
                "rendered": shown_phone,
            }
        )

    shown_plate = vehicle_plate
    if "vehicle_plate" in selected:
        shown_plate = "Unknown"
        noise.append(
            {
                "kind": "vehicle_plate_omitted",
                "field": "vehicle_plate",
                "original": vehicle_plate,
                "rendered": "omitted",
            }
        )

    plate_sentence = (
        "No registration number could be read or supplied from the available material. "
        if shown_plate == "Unknown"
        else f"A vehicle bearing registration {shown_plate} was noted near the place of occurrence. "
    )
    chosen_template = template_index if template_index is not None else rng.randrange(len(NARRATIVE_FRAMES))
    rendered_date = incident_date.strftime("%d %B %Y")
    station_name = f"{station} Police Station"
    prefix = NARRATIVE_FRAMES[chosen_template % len(NARRATIVE_FRAMES)].format(
        date=rendered_date,
        station=station,
        detail=INCIDENT_DETAILS[crime_type][chosen_template % 5],
    )
    provisions = SECTIONS[crime_type]
    provision_phrase = " and ".join(provisions)
    statute = STATUTES.get(crime_type, DEFAULT_STATUTE)
    amount = f"Rs. {amount_inr:,}"
    text = (
        f"{prefix}The reported occurrence was at {occurrence_area}, and the property involved was "
        f"valued at {amount}. The complainant's statement further records that, during preliminary enquiry, "
        f"the name {shown_name} and contact number {shown_phone} "
        f"appeared in the material supplied by the informant. {plate_sentence}"
        f"The information is recorded under {provision_phrase} of the {statute}. "
        "This record preserves the statement as received; every identity and alleged role requires "
        "independent verification by an authorised investigator."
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
    for value, label, search_from in (
        (station_name, "ORGANISATION", 0),
        (occurrence_area, "LOCATION", len(prefix)),
        (rendered_date, "DATE", 0),
        (statute, "STATUTE", 0),
        (amount, "AMOUNT", 0),
    ):
        start = text.index(value, search_from)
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
    for provision in provisions:
        start = text.index(provision)
        spans.append(
            NERSpan(
                fir_id=fir_id,
                start=start,
                end=start + len(provision),
                text=provision,
                label="PROVISION",
                score=1.0,
                extractor=Extractor.RULE,
            )
        )
    person_span, phone_span = spans[:2]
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
