from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass

from crimenet.resolve.normalise import normalise_identifier, normalise_phone, normalise_plate
from crimenet.schema.artifacts import (
    CallRecord,
    ERCluster,
    FIRDocument,
    FIRMention,
    FIRRelation,
    IdentityRegistryRecord,
    SightingRecord,
    TransactionRecord,
)
from crimenet.schema.edges import EdgeRecord
from crimenet.schema.enums import UNKNOWN, EdgeType, EntityType, Provenance
from crimenet.schema.nodes import NodeRecord


@dataclass(frozen=True)
class GraphArtifacts:
    nodes: tuple[NodeRecord, ...]
    edges: tuple[EdgeRecord, ...]


@dataclass
class _NodeState:
    label: EntityType
    attrs: dict[str, object]
    source_refs: set[str]
    confidence: float
    provenance: Provenance


def _stable_id(prefix: str, value: str) -> str:
    digest = hashlib.sha256(value.encode()).hexdigest()[:16]
    return f"{prefix}-{digest}"


def _clean_attrs(attrs: dict[str, object]) -> dict[str, object]:
    return {
        key: UNKNOWN if value is None or value == "" else value
        for key, value in attrs.items()
    }


def _source_ref(filename: str, record_id: str) -> str:
    return f"{filename}#{record_id}"


def build_graph(
    *,
    clusters: Iterable[ERCluster],
    mentions: Iterable[FIRMention],
    firs: Iterable[FIRDocument],
    calls: Iterable[CallRecord],
    transactions: Iterable[TransactionRecord],
    sightings: Iterable[SightingRecord],
    relations: Iterable[FIRRelation] = (),
    identities: Iterable[IdentityRegistryRecord] = (),
) -> GraphArtifacts:
    """Build typed graph contracts without a database or hidden-truth dependency."""

    mentions_by_id = {mention.mention_id: mention for mention in mentions}
    fir_list = list(firs)
    call_list = list(calls)
    transaction_list = list(transactions)
    sighting_list = list(sightings)
    relation_list = list(relations)
    identity_list = list(identities)

    node_states: dict[str, _NodeState] = {}
    edges: list[EdgeRecord] = []
    mention_to_node: dict[str, str] = {}

    def add_node(
        node_id: str,
        label: EntityType,
        attrs: dict[str, object],
        *,
        source_refs: list[str],
        confidence: float,
        provenance: Provenance = Provenance.EXTRACTED,
    ) -> None:
        attrs = _clean_attrs(attrs)
        existing = node_states.get(node_id)
        if existing and existing.label != label:
            raise ValueError(f"node {node_id} has conflicting labels")
        if existing:
            existing.attrs.update(attrs)
            existing.source_refs.update(source_refs)
            existing.confidence = max(existing.confidence, confidence)
        else:
            node_states[node_id] = _NodeState(
                label=label,
                attrs=attrs,
                source_refs=set(source_refs),
                confidence=confidence,
                provenance=provenance,
            )

    for fir in fir_list:
        add_node(
            fir.fir_id,
            EntityType.FIR,
            {"name": fir.fir_id, "station": fir.station, "date": fir.date.isoformat()},
            source_refs=[_source_ref("01_fir_docs.jsonl", fir.fir_id)],
            confidence=1.0,
        )

    for cluster in clusters:
        member_mentions = [
            mentions_by_id[ref] for ref in cluster.member_refs if ref in mentions_by_id
        ]
        unresolved = set(cluster.member_refs) - set(mentions_by_id)
        if unresolved:
            raise ValueError(f"cluster contains unknown mention refs: {sorted(unresolved)[:3]}")
        names = sorted({mention.surface for mention in member_mentions if mention.type == "PERSON"})
        source_refs = [mention.source_ref for mention in member_mentions]
        add_node(
            cluster.canonical_id,
            EntityType.PERSON,
            {
                "name": names[0] if names else UNKNOWN,
                "aliases": names[1:] if len(names) > 1 else [UNKNOWN],
                "review_state": str(cluster.review_state),
            },
            source_refs=source_refs,
            confidence=cluster.confidence,
            provenance=Provenance.INFERRED,
        )
        for mention in member_mentions:
            mention_to_node[mention.mention_id] = cluster.canonical_id
            edges.append(
                EdgeRecord(
                    src=cluster.canonical_id,
                    dst=mention.fir_id,
                    type=EdgeType.MENTIONED_IN,
                    weight=1.0,
                    attrs={"fir_id": mention.fir_id},
                    source_refs=[mention.source_ref],
                    confidence=mention.confidence,
                    provenance=Provenance.EXTRACTED,
                )
            )

    mention_type_to_entity = {
        "PHONE": EntityType.PHONE,
        "ACCOUNT": EntityType.ACCOUNT,
        "VEHICLE": EntityType.VEHICLE,
        "LOCATION": EntityType.LOCATION,
        "ORGANISATION": EntityType.ORGANISATION,
    }
    prefix_by_type = {
        "PHONE": "phone",
        "ACCOUNT": "account",
        "VEHICLE": "vehicle",
        "LOCATION": "location",
        "ORGANISATION": "org",
    }
    for mention in mentions_by_id.values():
        if mention.type not in mention_type_to_entity:
            continue
        value = mention.normalised
        if mention.type == "PHONE":
            value = normalise_phone(value)
        elif mention.type == "VEHICLE":
            value = normalise_plate(value)
        elif mention.type == "ACCOUNT":
            value = normalise_identifier(value)
        node_id = _stable_id(prefix_by_type[mention.type], value)
        mention_to_node[mention.mention_id] = node_id
        add_node(
            node_id,
            mention_type_to_entity[mention.type],
            {"name": mention.surface, "value": value},
            source_refs=[mention.source_ref],
            confidence=mention.confidence,
        )

    relation_types = {
        "USES_PHONE": EdgeType.USES,
        "USES_ACCOUNT": EdgeType.USES,
        "USES_VEHICLE": EdgeType.USES,
        "OWNS": EdgeType.OWNS,
        "MEMBER_OF": EdgeType.MEMBER_OF,
    }
    for relation in relation_list:
        src = mention_to_node.get(relation.head_mention)
        dst = mention_to_node.get(relation.tail_mention)
        if not src or not dst:
            continue
        edges.append(
            EdgeRecord(
                src=src,
                dst=dst,
                type=relation_types.get(relation.relation, EdgeType.ASSOCIATED_WITH),
                weight=1.0,
                attrs={"fir_id": relation.fir_id, "relation": relation.relation},
                source_refs=[
                    _source_ref(
                        "03b_fir_relations.jsonl",
                        f"{relation.fir_id}:{relation.head_mention}:{relation.tail_mention}",
                    )
                ],
                confidence=relation.confidence,
                provenance=Provenance.EXTRACTED,
            )
        )

    # Registry rows contain only operational identifiers. A Person-to-Account link is
    # created only when an extracted Person-to-Phone relation matches a registry phone.
    # This prevents synthetic identity names, communities, and hidden labels from
    # crossing the truth/inference firewall.
    accounts_by_phone: dict[str, list[tuple[str, str]]] = {}
    for identity in identity_list:
        account_ids: list[str] = []
        for account in identity.accounts:
            account_value = normalise_identifier(account)
            account_id = _stable_id("account", account_value)
            account_ids.append(account_id)
            add_node(
                account_id,
                EntityType.ACCOUNT,
                {"name": account_value, "value": account_value},
                source_refs=[identity.source_ref],
                confidence=1.0,
                provenance=Provenance.EXTRACTED,
            )
        for phone in identity.phones:
            phone_value = normalise_phone(phone)
            phone_id = _stable_id("phone", phone_value)
            add_node(
                phone_id,
                EntityType.PHONE,
                {"name": phone_value, "value": phone_value},
                source_refs=[identity.source_ref],
                confidence=1.0,
                provenance=Provenance.EXTRACTED,
            )
            accounts_by_phone.setdefault(phone_id, []).extend(
                (account_id, identity.source_ref) for account_id in account_ids
            )

    ownership_keys: set[tuple[str, str]] = set()
    for edge in tuple(edges):
        if edge.type != EdgeType.USES or edge.src not in node_states:
            continue
        if node_states[edge.src].label != EntityType.PERSON:
            continue
        for account_id, registry_ref in accounts_by_phone.get(edge.dst, []):
            key = (edge.src, account_id)
            if key in ownership_keys:
                continue
            ownership_keys.add(key)
            edges.append(
                EdgeRecord(
                    src=edge.src,
                    dst=account_id,
                    type=EdgeType.OWNS,
                    weight=1.0,
                    attrs={"match": "exact_phone_registry"},
                    source_refs=sorted({*edge.source_refs, registry_ref}),
                    confidence=edge.confidence,
                    provenance=Provenance.INFERRED,
                )
            )

    for call in call_list:
        caller = normalise_phone(call.caller_msisdn)
        callee = normalise_phone(call.callee_msisdn)
        caller_id = _stable_id("phone", caller)
        callee_id = _stable_id("phone", callee)
        ref = _source_ref("04_cdr_calls.parquet", call.call_id)
        add_node(caller_id, EntityType.PHONE, {"name": caller, "value": caller}, source_refs=[ref], confidence=1.0)
        add_node(callee_id, EntityType.PHONE, {"name": callee, "value": callee}, source_refs=[ref], confidence=1.0)
        edges.append(
            EdgeRecord(
                src=caller_id,
                dst=callee_id,
                type=EdgeType.CALLED,
                ts=call.ts,
                weight=1.0,
                attrs={"duration_s": call.duration_s, "tower_id": call.tower_id, "call_id": call.call_id},
                source_refs=[ref],
                confidence=1.0,
                provenance=Provenance.EXTRACTED,
            )
        )

    for transaction in transaction_list:
        src_value = normalise_identifier(transaction.src_account)
        dst_value = normalise_identifier(transaction.dst_account)
        src = _stable_id("account", src_value)
        dst = _stable_id("account", dst_value)
        ref = _source_ref("05_txn_edges.parquet", transaction.txn_id)
        add_node(src, EntityType.ACCOUNT, {"name": src_value, "value": src_value}, source_refs=[ref], confidence=1.0)
        add_node(dst, EntityType.ACCOUNT, {"name": dst_value, "value": dst_value}, source_refs=[ref], confidence=1.0)
        edges.append(
            EdgeRecord(
                src=src,
                dst=dst,
                type=EdgeType.TRANSACTED_WITH,
                ts=transaction.ts,
                weight=transaction.amount_inr,
                attrs={
                    "txn_id": transaction.txn_id,
                    "amount_inr": transaction.amount_inr,
                    "channel": transaction.channel,
                    "typology": transaction.saml_typology,
                    "is_flagged": transaction.is_flagged,
                },
                source_refs=[ref],
                confidence=1.0,
                provenance=Provenance.EXTRACTED,
            )
        )

    for sighting in sighting_list:
        vehicle = _stable_id("vehicle", sighting.vehicle_id)
        camera = _stable_id("camera", sighting.camera_id)
        ref = _source_ref("06_sightings.jsonl", sighting.sighting_id)
        add_node(vehicle, EntityType.VEHICLE, {"name": sighting.vehicle_id, "value": sighting.vehicle_id}, source_refs=[ref], confidence=sighting.plate_conf)
        add_node(camera, EntityType.CAMERA, {"name": sighting.camera_id, "value": sighting.camera_id}, source_refs=[ref], confidence=1.0)
        edges.append(
            EdgeRecord(
                src=vehicle,
                dst=camera,
                type=EdgeType.OBSERVED_AT,
                ts=sighting.ts,
                weight=1.0,
                attrs={
                    "sighting_id": sighting.sighting_id,
                    "plate_read": sighting.plate_read,
                    "plate_status": str(sighting.plate_status),
                    "similarity": sighting.plate_conf,
                },
                source_refs=[ref],
                confidence=sighting.plate_conf,
                provenance=Provenance.EXTRACTED,
            )
        )

    edges.sort(key=lambda edge: (str(edge.type), edge.src, edge.dst, str(edge.ts)))
    graph_nodes = tuple(
        NodeRecord(
            node_id=node_id,
            label=state.label,
            attrs={**state.attrs, "source_refs": sorted(state.source_refs)},
            provenance=state.provenance,
            confidence=state.confidence,
        )
        for node_id in sorted(node_states)
        for state in (node_states[node_id],)
    )
    return GraphArtifacts(
        nodes=graph_nodes,
        edges=tuple(edges),
    )
