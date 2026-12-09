"""Maintenance knowledge graph: the shared ontology (schema) and save/load helpers.

Every factory builds its OWN graph from its OWN data, but all graphs must follow this one ontology.
Graphs are stored as plain JSON ({"nodes": [...], "edges": [...]}) and loaded as networkx MultiDiGraph objects.
"""
import json
from pathlib import Path

import networkx as nx

ONTOLOGY = {
    "version": "1.0",
    "node_types": {
        "Factory": "a production site (here: one machine-model group)",
        "Machine": "a physical machine with an age",
        "Component": "a replaceable component of a machine (comp1-comp4)",
        "Sensor": "a telemetry channel (volt, rotate, pressure, vibration)",
        "ErrorCode": "an error code logged by a machine (error1-error5)",
        "FailureMode": "failure of one component type; carries statistics learned from the factory's own history",
        "MaintenanceAction": "a maintenance action (replace a component)",
        "PhysicalCondition": "a generic physical condition that a sensor can indicate (domain knowledge)",
        "FailureEvent": "one recorded failure (machine, time, component)",
        "ErrorEvent": "one logged error (machine, time, code)",
        "MaintenanceEvent": "one recorded maintenance replacement (machine, time, component)",
    },
    "relations": {
        "BELONGS_TO": {"domain": "Machine", "range": "Factory", "provenance": "schema"},
        "HAS_COMPONENT": {"domain": "Machine", "range": "Component", "provenance": "schema"},
        "HAS_SENSOR": {"domain": "Machine", "range": "Sensor", "provenance": "schema"},
        "PRECEDES": {"domain": "ErrorCode", "range": "FailureMode", "provenance": "local data (training period)",
                     "properties": "rate, baseline, lift, n_failures, n_preceded, window_h"},
        "SYMPTOM_OF": {"domain": "Sensor", "range": "FailureMode", "provenance": "local data (training period)",
                       "properties": "mean_shift_z, n_failures, window_h"},
        "AFFECTS": {"domain": "FailureMode", "range": "Component", "provenance": "schema"},
        "REMEDIATED_BY": {"domain": "FailureMode", "range": "MaintenanceAction", "provenance": "local data (training period)",
                          "properties": "rate, n_failures"},
        "ACTS_ON": {"domain": "MaintenanceAction", "range": "Component", "provenance": "schema"},
        "INDICATES": {"domain": "Sensor", "range": "PhysicalCondition", "provenance": "domain knowledge (generic)"},
        "HAD_FAILURE": {"domain": "Machine", "range": "FailureEvent", "provenance": "local data"},
        "OF_MODE": {"domain": "FailureEvent", "range": "FailureMode", "provenance": "local data"},
        "HAD_ERROR": {"domain": "Machine", "range": "ErrorEvent", "provenance": "local data"},
        "OF_CODE": {"domain": "ErrorEvent", "range": "ErrorCode", "provenance": "local data"},
        "HAD_MAINTENANCE": {"domain": "Machine", "range": "MaintenanceEvent", "provenance": "local data"},
        "ON_COMPONENT": {"domain": "MaintenanceEvent", "range": "Component", "provenance": "local data"},
    },
}


def allowed_triples():
    return {(r["domain"], name, r["range"]) for name, r in ONTOLOGY["relations"].items()}


def validate_kg(G):
    """Return the set of (source_type, relation, target_type) triples that the ontology does not allow."""
    ok, bad = allowed_triples(), set()
    for u, v, d in G.edges(data=True):
        t = (G.nodes[u]["type"], d["relation"], G.nodes[v]["type"])
        if t not in ok:
            bad.add(t)
    unknown_nodes = {a["type"] for _, a in G.nodes(data=True)} - set(ONTOLOGY["node_types"])
    return bad, unknown_nodes


def save_kg(G, path):
    data = {"nodes": [{"node_id": n, **a} for n, a in G.nodes(data=True)],
            "edges": [{"from": u, "to": v, **a} for u, v, a in G.edges(data=True)]}
    with open(path, "w") as f:
        json.dump(data, f)


def load_kg(path):
    with open(path) as f:
        data = json.load(f)
    G = nx.MultiDiGraph()
    for n in data["nodes"]:
        attrs = {k: v for k, v in n.items() if k != "node_id"}
        G.add_node(n["node_id"], **attrs)
    for e in data["edges"]:
        attrs = {k: v for k, v in e.items() if k not in ("from", "to")}
        G.add_edge(e["from"], e["to"], **attrs)
    return G
