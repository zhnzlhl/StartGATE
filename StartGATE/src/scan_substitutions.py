"""Fixed-model single-base substitution scanner with exact window signed_position."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
from typing import Any, Iterable

from src.scan_protocol import BASES, load_protocol, mutation_index, protect_positions


SCHEMA = [
    "record_id",
    "relation_group",
    "dataset_scope",
    "position_index",
    "signed_position",
    "transcript_position",
    "trinucleotide_background",
    "reference_base",
    "replace_with",
    "baseline_margin",
    "substituted_margin",
    "delta_margin",
    "protected",
    "protection_reason",
    "observable",
    "feature_receipt",
]


def _sequence(record: dict[str, Any]) -> str:
    sequence = record.get("sequence_ref") or record.get("sequence_ref_masked") or record.get("sequence")
    if not isinstance(sequence, str) or not sequence:
        record_id = record.get("record_id", record.get("variant_id", record.get("dataset_row", "")))
        raise ValueError(f"record {record_id!r} has no usable sequence_ref")
    return sequence.upper()


def validate_scan_record(record: dict[str, Any], protocol: dict[str, Any]) -> None:
    sequence = _sequence(record)
    expected_length = int(protocol["graph_bp"])
    if len(sequence) != expected_length or any(base not in BASES + "N" for base in sequence):
        record_id = record.get("record_id", record.get("variant_id", record.get("dataset_row", "")))
        raise ValueError(f"record {record_id!r} sequence_ref must be {expected_length} A/C/G/T/N bases")
    center = mutation_index(record)
    observed = record.get("nucleotide_observed_mask", record.get("graph_node_observed_mask"))
    if observed is not None:
        if len(observed) != expected_length:
            raise ValueError(f"record observed mask length {len(observed)} != {expected_length}")
        if not observed[center] or sequence[center] not in BASES:
            raise ValueError("mutation position must be observed and A/C/G/T")


def _signed_position(record: dict[str, Any], index: int) -> int:
    # Always compute signed offset in 93 bp window coordinates rather than indexing
    # graph_signed_positions (which is stored in graph-node BFS order).
    return int(index - mutation_index(record))


def _transcript_position(record: dict[str, Any], index: int) -> Any:
    positions = record.get("transcript_positions")
    if positions is not None and len(positions) == len(_sequence(record)):
        return positions[index]
    return None


def _trinucleotide(sequence: str, index: int) -> str | None:
    if index <= 0 or index >= len(sequence) - 1:
        return None
    context = sequence[index - 1 : index + 2]
    return context if all(base in BASES for base in context) else None


def _observed_mask(record: dict[str, Any], sequence: str) -> list[bool] | None:
    observed = record.get("nucleotide_observed_mask")
    if observed is None:
        observed = record.get("graph_node_observed_mask")
    if observed is not None and len(observed) != len(sequence):
        raise ValueError("observed mask length does not match sequence")
    return [bool(value) for value in observed] if observed is not None else None


def iter_eligible_substitutions(record: dict[str, Any], protocol: dict[str, Any] | None = None) -> Iterable[dict[str, Any]]:
    sequence = _sequence(record)
    expected_length = int((protocol or {}).get("graph_bp", len(sequence)))
    if len(sequence) != expected_length:
        raise ValueError(f"sequence length {len(sequence)} != {expected_length}")
    observed = _observed_mask(record, sequence)
    protected = protect_positions(record)
    for index, reference in enumerate(sequence):
        if reference not in BASES:
            continue
        if observed is not None and not observed[index]:
            continue
        if index in protected:
            continue
        for alternative in BASES:
            if alternative == reference:
                continue
            yield {
                "record_id": record.get("record_id", record.get("variant_id", str(record.get("dataset_row", "")))),
                "relation_group": record.get("relation_group", record.get("group", "")),
                "dataset_scope": record.get("dataset_scope", record.get("partition", "")),
                "position_index": index,
                "signed_position": _signed_position(record, index),
                "transcript_position": _transcript_position(record, index),
                "trinucleotide_background": _trinucleotide(sequence, index),
                "reference_base": reference,
                "replace_with": alternative,
                "protected": False,
                "protection_reason": "",
                "observable": True,
            }


def _request(record: dict[str, Any], sequence: str, kind: str, substitution: dict[str, Any] | None = None) -> dict[str, Any]:
    request = dict(record)
    request["sequence_ref"] = sequence
    request["sequence"] = sequence
    request["_request_kind"] = kind
    request["feature_receipt"] = {
        "sequence_sha256": hashlib.sha256(sequence.encode("ascii")).hexdigest(),
        "protocol": "unified_symmetric_codon_93_v1",
        "recompute_sequence_features": True,
        "reuse_graph_edges": True,
        "reuse_annotation13": True,
    }
    if substitution is not None:
        request["substitution"] = dict(substitution)
    return request


def _call_model(model: Any, requests: list[dict[str, Any]], device: Any) -> Any:
    if hasattr(model, "scan_batch"):
        return model.scan_batch(requests, device=device)
    if hasattr(model, "predict_batch"):
        return model.predict_batch(requests, device=device)
    if callable(model):
        try:
            return model(requests, device=device)
        except TypeError:
            return model(requests)
    raise TypeError("model must expose scan_batch/predict_batch or be callable")


def _parse_margins(outputs: Any, requests: list[dict[str, Any]]) -> list[float]:
    if isinstance(outputs, dict):
        outputs = outputs.get("margins", outputs.get("margin"))
    values = list(outputs)
    if len(values) != len(requests):
        raise ValueError(f"model returned {len(values)} margins for {len(requests)} requests")
    return [float(v.get("margin", v.get("baseline_margin")) if isinstance(v, dict) else v) for v in values]


def scan_batch(model: Any, records: Iterable[dict[str, Any]], device: Any = None, protocol: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    records = list(records)
    requests: list[dict[str, Any]] = []
    substitutions_by_record: list[list[dict[str, Any]]] = []
    for record in records:
        sequence = _sequence(record)
        substitutions = list(iter_eligible_substitutions(record, protocol))
        substitutions_by_record.append(substitutions)
        requests.append(_request(record, sequence, "baseline"))
        for substitution in substitutions:
            changed = list(sequence)
            changed[int(substitution["position_index"])] = substitution["replace_with"]
            requests.append(_request(record, "".join(changed), "substitution", substitution))
    margins = _parse_margins(_call_model(model, requests, device), requests)
    output: list[dict[str, Any]] = []
    cursor = 0
    for record, substitutions in zip(records, substitutions_by_record):
        baseline = margins[cursor]
        baseline_receipt = requests[cursor]["feature_receipt"]
        cursor += 1
        for substitution in substitutions:
            substituted = margins[cursor]
            sub_receipt = requests[cursor]["feature_receipt"]
            cursor += 1
            row = dict(substitution)
            row.update(
                baseline_margin=baseline,
                substituted_margin=substituted,
                delta_margin=baseline - substituted,
                feature_receipt={"baseline": baseline_receipt, "substituted": sub_receipt},
            )
            output.append(row)
    return output


def scan_records(model: Any, records: Iterable[dict[str, Any]], device: Any = None, protocol: dict[str, Any] | None = None, batch_records: int = 1) -> list[dict[str, Any]]:
    size = int(batch_records)
    if size < 1:
        raise ValueError("batch_records must be positive")
    values = list(records)
    output: list[dict[str, Any]] = []
    for start in range(0, len(values), size):
        output.extend(scan_batch(model, values[start : start + size], device=device, protocol=protocol))
    return output


def write_scan_outputs(output_root: str | Path, rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    jsonl = output / "substitutions.jsonl"
    tmp_jsonl = output / "substitutions.jsonl.partial"
    with tmp_jsonl.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp_jsonl, jsonl)

    csv_path = output / "substitutions.csv"
    tmp_csv = output / "substitutions.csv.partial"
    with tmp_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCHEMA)
        writer.writeheader()
        for row in rows:
            values = dict(row)
            values["feature_receipt"] = json.dumps(values.get("feature_receipt", {}), sort_keys=True)
            writer.writerow({key: values.get(key, "") for key in SCHEMA})
    os.replace(tmp_csv, csv_path)

    def digest(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    manifest = {"rows": len(rows), "files": {jsonl.name: digest(jsonl), csv_path.name: digest(csv_path)}}
    tmp_m = output / "SCAN_MANIFEST.json.partial"
    tmp_m.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_m, output / "SCAN_MANIFEST.json")
    return manifest


def _load_adapter(spec: str, args: Any) -> Any:
    module_name, function_name = spec.split(":", 1)
    factory = getattr(importlib.import_module(module_name), function_name)
    return factory(args)


def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run unified corrected13 substitutions with injected adapter")
    parser.add_argument("--records-jsonl", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--adapter", default="src.scan_model_adapter:build_model")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--fasta", required=True)
    parser.add_argument("--msa", required=True)
    parser.add_argument("--gpn-model", required=True)
    parser.add_argument("--hyena-root", required=True)
    parser.add_argument("--calm-root", required=True)
    parser.add_argument("--calm-weights", required=True)
    parser.add_argument("--protocol", default=str(Path(__file__).resolve().parents[1] / "protocol.json"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--hyena-device", default="cpu")
    parser.add_argument("--batch-records", type=int, default=1)
    args = parser.parse_args()
    records = [json.loads(line) for line in Path(args.records_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    protocol = load_protocol(args.protocol)
    for idx, rec in enumerate(records, 1):
        validate_scan_record(rec, protocol)
    model = _load_adapter(args.adapter, args)
    manifest = write_scan_outputs(
        args.output_root,
        scan_records(model, records, device=args.device, protocol=protocol, batch_records=args.batch_records),
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    _main()
