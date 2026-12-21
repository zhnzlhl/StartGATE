"""Immutable protocol loader and protection helpers for unified 93 bp rule validation."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import json
from pathlib import Path
from typing import Any


BASES = "ACGT"


def load_protocol(path: str | Path) -> dict[str, Any]:
    protocol = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    required = {
        "protocol",
        "graph_bp",
        "transcript_nt",
        "annotation_dim",
        "total_rows",
        "development_rows",
        "independent_test_rows",
        "clinvar159_rows",
        "model_seed",
        "rule_split_seed",
        "protected_positions",
    }
    missing = sorted(required - set(protocol))
    if missing:
        raise ValueError(f"protocol is missing fields: {missing}")
    if protocol["graph_bp"] != 93 or protocol["transcript_nt"] != 93:
        raise ValueError("unified93 requires 93 bp graph and 93 bp transcript annotation windows")
    if protocol["annotation_dim"] != 13:
        raise ValueError("corrected13 requires thirteen annotation dimensions")
    return protocol


def mutation_index(record: dict[str, Any]) -> int:
    value = record.get("mutation_window_index")
    if value is None or value == "":
        raise ValueError("record has no mutation_window_index")
    try:
        index = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid mutation_window_index: {value!r}") from exc
    sequence = record.get("sequence_ref", record.get("sequence"))
    if sequence is not None and not 0 <= index < len(sequence):
        raise ValueError(f"mutation_window_index outside sequence: {index}")
    return index


def _start_positions(record: dict[str, Any]) -> dict[int, str]:
    positions: dict[int, str] = {}
    explicit = record.get("verified_start_codon_positions")
    if explicit is None:
        explicit = record.get("start_codon_positions")
    if explicit is not None:
        if isinstance(explicit, dict):
            explicit = explicit.keys()
        for value in explicit:
            try:
                positions[int(value)] = "verified_start_codon"
            except (TypeError, ValueError):
                continue

    for token in record.get("coding_tokens") or []:
        if not isinstance(token, dict):
            continue
        codon = str(token.get("ref", "")).upper()
        aa_position = token.get("reference_aa_position")
        codon_index = token.get("cds_codon_index")
        is_start = codon == "ATG" and (aa_position == 1 or codon_index == 0)
        if not is_start:
            continue
        for value in token.get("window_indices") or []:
            try:
                positions[int(value)] = "verified_start_codon"
            except (TypeError, ValueError):
                continue
    return positions


def protect_positions(record: dict[str, Any]) -> dict[int, str]:
    protected = {mutation_index(record): "mutation_window_index"}
    protected.update(_start_positions(record))
    return protected
