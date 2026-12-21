"""Export unified ClinVar159 scanner records joining cohort, windows_93, and annotations_48."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import argparse
import csv
import gzip
import json
from pathlib import Path
from typing import Any

from src.scan_protocol import load_protocol


def _read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _read_annotations(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    fields = [field for field in (list(rows[0]) if rows else []) if field not in {"dataset_row", "variant_id"}]
    return rows, fields


def _validate_scan_window(window: dict[str, Any], scope: str, dataset_row: Any) -> None:
    sequence = window.get("sequence_ref") or window.get("sequence_ref_masked")
    if window.get("length_nt") != 93:
        raise ValueError(f"{scope} row {dataset_row} has length_nt={window.get('length_nt')!r}, expected 93")
    if not isinstance(sequence, str) or len(sequence) != 93 or any(base not in "ACGTN" for base in sequence.upper()):
        raise ValueError(f"{scope} row {dataset_row} has no usable 93 bp sequence_ref_masked")
    observed = window.get("nucleotide_observed_mask")
    if not isinstance(observed, list) or len(observed) != 93:
        raise ValueError(f"{scope} row {dataset_row} has no 93-position nucleotide_observed_mask")
    index = window.get("mutation_window_index")
    if not isinstance(index, int) or not 0 <= index < 93:
        raise ValueError(f"{scope} row {dataset_row} has invalid mutation_window_index={index!r}")
    if not observed[index] or sequence[index] not in "ACGT":
        raise ValueError(f"{scope} row {dataset_row} mutation position is not observed")


def export_clinvar_records(cohort_path: Path, windows_path: Path, annotations_path: Path, protocol_path: Path) -> list[dict[str, Any]]:
    protocol = load_protocol(protocol_path)
    rows = _read_tsv(cohort_path)
    with gzip.open(windows_path, "rt", encoding="utf-8") as handle:
        windows = [json.loads(line) for line in handle if line.strip()]
    annotations, fields = _read_annotations(annotations_path)
    if len(rows) != protocol["clinvar159_rows"] or len({row["variant_id"] for row in rows}) != len(rows):
        raise ValueError("expected 159 unique ClinVar variants")
    if len(windows) != len(rows) or len(annotations) != len(rows):
        raise ValueError("ClinVar row counts do not match across cohort, windows, and annotations")
    if len(fields) != protocol["annotation_dim"]:
        raise ValueError("annotation column count changed")

    exported = []
    for row, window, annotation in zip(rows, windows, annotations):
        if str(row["dataset_row"]) != str(window.get("dataset_row")) or str(row["dataset_row"]) != str(annotation.get("dataset_row")):
            raise ValueError(f"input identity mismatch at dataset_row {row['dataset_row']}")
        if row.get("variant_id") != window.get("variant_id") or row.get("variant_id") != annotation.get("variant_id"):
            raise ValueError(f"variant identity mismatch at dataset_row {row['dataset_row']}")
        if window.get("group") != "clinvar159" or window.get("partition") != "temporal_test":
            raise ValueError("unexpected cohort in unified windows")
        _validate_scan_window(window, "clinvar159", row["dataset_row"])
        relation_group = (
            row.get("relation_group")
            or row.get("local_relation_groups_MANE_codon")
            or row.get("local_relation_groups_MANE_transcript")
            or row.get("local_relation_groups_window128")
            or row.get("local_relation_groups_same_gene")
            or window.get("relation_group")
            or row.get("group")
            or window.get("group")
            or ""
        )
        record = dict(window)
        if not record.get("sequence_ref"):
            record["sequence_ref"] = record.get("sequence_ref_masked")
            record["sequence_source"] = "sequence_ref_masked"
        record.update(
            record_id=row["variant_id"],
            variant_id=row["variant_id"],
            dataset_row=int(row["dataset_row"]),
            relation_group=str(relation_group),
            dataset_scope="clinvar159",
            label=row.get("label", row.get("Label", "")),
            annotation13={field: annotation.get(field, "") for field in fields},
        )
        exported.append(record)
    return exported


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=Path(__file__).resolve().parents[1] / "protocol.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = export_clinvar_records(args.cohort, args.windows, args.annotations, args.protocol)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_name(args.output.name + ".partial")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(args.output)
    print(f"Wrote {len(rows)} unified ClinVar records to {args.output}")


if __name__ == "__main__":
    main()
