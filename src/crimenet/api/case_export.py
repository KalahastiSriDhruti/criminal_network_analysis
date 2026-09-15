from __future__ import annotations

import html
from collections.abc import Iterable
from datetime import UTC, datetime
from io import BytesIO

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .store import RunStore

DISCLAIMER = (
    "Investigator decision-support export. Scores and links are not determinations of guilt. "
    "Verify every cited source before action."
)


def _source_refs(value: object) -> Iterable[str]:
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "source_refs" and isinstance(item, list):
                yield from (str(ref) for ref in item)
            else:
                yield from _source_refs(item)
    elif isinstance(value, list):
        for item in value:
            yield from _source_refs(item)


def build_case_record(store: RunStore, entity_id: str) -> dict | None:
    entity = store.entity(entity_id)
    if entity is None:
        return None
    evidence = store.evidence.get(entity_id)
    refs = sorted(set(_source_refs(evidence or {})))
    resolved = []
    unresolved = []
    for ref in refs:
        record = store.raw(ref)
        if record is None:
            unresolved.append(ref)
        else:
            resolved.append(record)
    return {
        "schema_version": "1.0",
        "generated_at": datetime.now(UTC).isoformat(),
        "entity": entity,
        "risk_evidence": evidence,
        "timeline": store.timeline(entity_id),
        "resolved_sources": resolved,
        "unresolved_source_refs": unresolved,
        "evaluation_status": store.ledger,
        "disclaimer": DISCLAIMER,
    }


def _safe(value: object, limit: int = 500) -> str:
    text = str(value).encode("latin-1", "replace").decode("latin-1")
    return html.escape(text[:limit] + ("..." if len(text) > limit else ""))


def render_case_pdf(case: dict) -> bytes:
    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title=f"Sutra case export - {case['entity']['node_id']}",
        author="Sutra",
    )
    styles = getSampleStyleSheet()
    title = ParagraphStyle(
        "SutraTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=24,
        leading=29,
        textColor=colors.HexColor("#12372A"),
        alignment=TA_CENTER,
        spaceAfter=14,
    )
    section = ParagraphStyle(
        "SutraSection",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=16,
        textColor=colors.HexColor("#12372A"),
        spaceBefore=10,
        spaceAfter=6,
    )
    body = ParagraphStyle("SutraBody", parent=styles["BodyText"], fontSize=9, leading=13)
    warning = ParagraphStyle(
        "SutraWarning",
        parent=body,
        borderColor=colors.HexColor("#C27A16"),
        borderWidth=1,
        borderPadding=9,
        backColor=colors.HexColor("#FFF7E8"),
        leading=14,
    )

    entity = case["entity"]
    evidence = case.get("risk_evidence") or {}
    story = [
        Spacer(1, 18 * mm),
        Paragraph("SUTRA", title),
        Paragraph("Investigator Evidence Record", styles["Heading1"]),
        Spacer(1, 5 * mm),
        Paragraph(_safe(case["disclaimer"]), warning),
        Spacer(1, 8 * mm),
        Table(
            [
                ["Entity ID", _safe(entity["node_id"])],
                ["Label", _safe(entity.get("label", "Unknown"))],
                ["Risk label", _safe(evidence.get("label", "No risk record"))],
                ["Risk score", _safe(evidence.get("score", "Unknown"))],
                ["Independent sources", _safe(evidence.get("n_source_types", 0))],
                ["Generated", _safe(case["generated_at"])],
            ],
            colWidths=[48 * mm, 105 * mm],
            style=TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E7F0EB")),
                    ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#12372A")),
                    ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                    ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#A9B8AF")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]
            ),
        ),
        PageBreak(),
        Paragraph("Evidence summary", section),
        Paragraph(_safe(evidence.get("narrative", "No evidence narrative available.")), body),
    ]

    for contribution in evidence.get("contributions", []):
        story.extend(
            [
                Spacer(1, 3 * mm),
                Paragraph(
                    f"<b>{_safe(contribution.get('feature', 'Evidence'))}</b> - "
                    f"{_safe(contribution.get('points', 0))} points",
                    body,
                ),
                Paragraph(
                    "Source refs: " + _safe(", ".join(contribution.get("source_refs", []))),
                    body,
                ),
            ]
        )

    story.extend([Paragraph("Resolved source records", section)])
    for source in case["resolved_sources"]:
        record = source["record"]
        identifier = next(
            (
                record[key]
                for key in ("fir_id", "call_id", "txn_id", "sighting_id")
                if key in record
            ),
            "Record",
        )
        story.extend(
            [
                Paragraph(f"<b>{_safe(identifier)}</b> - {_safe(source['ref'])}", body),
                Paragraph(_safe(record.get("text", record), 900), body),
                Spacer(1, 3 * mm),
            ]
        )
    if case["unresolved_source_refs"]:
        story.extend(
            [
                Paragraph("Unresolved references", section),
                Paragraph(_safe(", ".join(case["unresolved_source_refs"])), warning),
            ]
        )

    failures = [
        metric for metric in case["evaluation_status"].get("metrics", []) if not metric["passed"]
    ]
    story.extend(
        [
            Paragraph("Evaluation status", section),
            Paragraph(
                _safe(
                    f"{len(failures)} current evaluation gate(s) fail. "
                    "This limitation must accompany interpretation of the ranking."
                ),
                warning if failures else body,
            ),
        ]
    )

    def footer(canvas, doc) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#5D6A62"))
        canvas.drawString(18 * mm, 10 * mm, "Sutra - restricted investigator support")
        canvas.drawRightString(192 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()

    document.build(story, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()
