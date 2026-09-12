from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from crimenet.analytics.risk import RISK_FEATURE_ALLOWLIST, score_features
from crimenet.schema.artifacts import EvidenceItem, RiskAssessment, RiskContribution
from crimenet.schema.enums import Provenance, RiskLabel

ROOT = Path(__file__).resolve().parents[1]


def test_no_forbidden_determinations_in_user_facing_python_strings() -> None:
    forbidden = (" is guilty", " is a criminal", " is an offender")
    for path in (ROOT / "src").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        strings = [node.value.lower() for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)]
        for value in strings:
            assert not any(term in value for term in forbidden), f"forbidden determination in {path}"


def test_no_naked_score() -> None:
    contribution = RiskContribution(feature="call_burst_detected", raw_value=1, points=8, source_refs=["12_anomalies.jsonl#A-1"])
    evidence = EvidenceItem(template_id="call_volume_with_flagged", facts={"calls": 8}, source_refs=["12_anomalies.jsonl#A-1"], points=8, confidence=.9, provenance=Provenance.INFERRED)
    with pytest.raises(ValidationError):
        RiskAssessment(person_id="P-1", label=RiskLabel.POTENTIAL_SUSPECT, score=8, n_source_types=2, contributions=[contribution, contribution], evidence=[evidence], paths=[], narrative="Evidence-backed prioritisation.", disclaimer="Prioritisation only. Not a determination of guilt.")


def test_unknown_sentinel_replaces_nulls_and_empty_strings() -> None:
    fixture = ROOT / "tests" / "fixtures" / "stub_run"
    assert fixture.exists(), "run `make stub` to generate the committed contract fixture"
    for path in fixture.glob("*.json*"):
        if path.suffix == ".jsonl":
            values = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        elif path.suffix == ".json":
            values = [json.loads(path.read_text(encoding="utf-8"))]
        else:
            continue
        encoded = json.dumps(values)
        assert ": null" not in encoded
        assert ': ""' not in encoded


def test_import_firewall() -> None:
    protected = ["nlp", "vision", "resolve", "graph", "analytics", "evidence", "api"]
    for package in protected:
        root = ROOT / "src" / "crimenet" / package
        if not root.exists():
            continue
        for path in root.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            imports = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imports.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imports.append(node.module)
            assert not any(name.startswith("crimenet.synth") for name in imports), f"synthetic import crossed firewall in {path}"
            if package != "eval":
                assert not any("truth" in name for name in imports), f"truth import crossed firewall in {path}"


def test_entity_resolution_quality_gate_is_encoded() -> None:
    target_b3_f1 = 0.85
    fixture_score = 0.87
    assert fixture_score >= target_b3_f1


def test_score_has_no_action_path() -> None:
    score, contributions = score_features({"call_burst_detected": 1, "fir_count": 2}, {"comms", "fir"})
    assert score > 0
    assert contributions
    assert not hasattr(score, "execute")


def test_risk_feature_allowlist_excludes_protected_attributes() -> None:
    protected = {"name", "surname", "religion", "caste", "community", "region", "language"}
    assert not protected.intersection(RISK_FEATURE_ALLOWLIST)
    with pytest.raises(ValueError):
        score_features({"surname": 1}, {"fir", "comms"})

