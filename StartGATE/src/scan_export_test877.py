"""Export unified 877 independent test scanner records joining TSV, windows_93, annotations_93, and reference predictions."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import argparse
import csv
import gzip
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.scan_protocol import load_protocol
from src.scan_substitutions import iter_eligible_substitutions, validate_scan_record


def _read_tsv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _read_csv(path: Path) -> Tuple[List[Dict[str, str]], List[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    fields = [f for f in (list(rows[0]) if rows else []) if f not in {"dataset_row", "variant_id"}]
    return rows, fields


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _validate_scan_window(window: Dict[str, Any], dataset_row: Any) -> None:
    sequence = window.get("sequence_ref") or window.get("sequence_ref_masked")
    if window.get("length_nt") != 93:
        raise ValueError(f"row {dataset_row} has length_nt={window.get('length_nt')!r}, expected 93")
    if not isinstance(sequence, str) or len(sequence) != 93 or any(base not in "ACGTN" for base in sequence.upper()):
        raise ValueError(f"row {dataset_row} has no usable 93 bp sequence_ref_masked")
    observed = window.get("nucleotide_observed_mask")
    if not isinstance(observed, list) or len(observed) != 93:
        raise ValueError(f"row {dataset_row} has no 93-position nucleotide_observed_mask")
    index = window.get("mutation_window_index")
    if not isinstance(index, int) or not 0 <= index < 93:
        raise ValueError(f"row {dataset_row} has invalid mutation_window_index={index!r}")
    if not observed[index] or sequence[index] not in "ACGT":
        raise ValueError(f"row {dataset_row} mutation position is not observed")


def export_877_records(
    cohort_path: Path,
    windows_path: Path,
    annotations_path: Path,
    predictions_path: Path,
    protocol_path: Path,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    protocol = load_protocol(protocol_path)
    cohort_rows = _read_tsv(cohort_path)
    if len(cohort_rows) != int(protocol["independent_test_rows"]):
        raise ValueError(f"expected {protocol['independent_test_rows']} rows in {cohort_path}, got {len(cohort_rows)}")
    if len({r["variant_id"] for r in cohort_rows}) != len(cohort_rows):
        raise ValueError("duplicate variant_id in independent_test.tsv")

    ann_rows, ann_fields = _read_csv(annotations_path)
    if len(ann_fields) != int(protocol["annotation_dim"]):
        raise ValueError(f"expected {protocol['annotation_dim']} annotation columns, got {len(ann_fields)}")
    ann_by_row: Dict[int, Dict[str, str]] = {int(r["dataset_row"]): r for r in ann_rows}

    pred_rows, _ = _read_csv(predictions_path)
    pred_by_row: Dict[int, Dict[str, str]] = {int(r["dataset_row"]): r for r in pred_rows}

    win_by_row: Dict[int, Dict[str, Any]] = {}
    with gzip.open(windows_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            w = json.loads(line)
            if w.get("partition") == "independent_test":
                win_by_row[int(w["dataset_row"])] = w

    cohort_ids = {int(r["dataset_row"]) for r in cohort_rows}
    if cohort_ids != set(win_by_row) or not cohort_ids.issubset(set(ann_by_row)) or cohort_ids != set(pred_by_row):
        raise ValueError("dataset_row mismatch across independent_test.tsv, windows_93, annotations_93, and reference predictions")

    exported: List[Dict[str, Any]] = []
    mode_counts: Counter = Counter()
    total_eligible_positions = 0
    total_substitutions = 0
    groups_all = set()
    groups_anchored = set()

    for row in cohort_rows:
        dr = int(row["dataset_row"])
        vid = row["variant_id"]
        win = win_by_row[dr]
        ann = ann_by_row[dr]
        pred = pred_by_row[dr]

        if win.get("variant_id") != vid or ann.get("variant_id") != vid or pred.get("variant_id") != vid:
            raise ValueError(f"variant_id mismatch at dataset_row={dr}: {vid}")
        if str(win.get("group")) != str(row["group"]) or str(pred.get("group")) != str(row["group"]):
            raise ValueError(f"group mismatch at dataset_row={dr}: {vid}")
        if int(win.get("Label")) != int(row["Label"]) or int(pred.get("Label")) != int(row["Label"]):
            raise ValueError(f"Label mismatch at dataset_row={dr}: {vid}")

        _validate_scan_window(win, dr)
        record = dict(win)
        if not record.get("sequence_ref"):
            record["sequence_ref"] = record.get("sequence_ref_masked")
            record["sequence_source"] = "sequence_ref_masked"

        relation_group = str(row["group"])
        record.update(
            record_id=vid,
            variant_id=vid,
            dataset_row=dr,
            relation_group=relation_group,
            source_group=str(row.get("source_group", "")),
            dataset_scope="independent_test_877",
            label=int(row["Label"]),
            reference_probability=float(pred["probability"]),
            annotation13={field: ann.get(field, "") for field in ann_fields},
        )
        validate_scan_record(record, protocol)
        subs = list(iter_eligible_substitutions(record, protocol))
        n_subs = len(subs)
        if n_subs == 0 or n_subs % 3 != 0:
            raise ValueError(f"unexpected eligible substitutions {n_subs} for {vid}")

        total_substitutions += n_subs
        total_eligible_positions += n_subs // 3
        mode = str(record.get("representation_mode", ""))
        mode_counts[mode] += 1
        groups_all.add(relation_group)
        if mode == "start_codon_anchored":
            groups_anchored.add(relation_group)
            sc_indices = [i for i, reg in enumerate(record.get("regions") or []) if reg == "start_codon"]
            if sc_indices != [45, 46, 47]:
                raise ValueError(f"start_codon_anchored record {vid} has start_codon at {sc_indices}, expected [45, 46, 47]")

        exported.append(record)

    manifest = {
        "protocol": protocol["protocol"],
        "dataset_scope": "independent_test_877",
        "records": len(exported),
        "positives": sum(1 for r in exported if int(r["label"]) == 1),
        "negatives": sum(1 for r in exported if int(r["label"]) == 0),
        "relation_groups": len(groups_all),
        "start_codon_anchored_groups": len(groups_anchored),
        "representation_modes": dict(sorted(mode_counts.items())),
        "expected_eligible_positions": total_eligible_positions,
        "expected_substitutions": total_substitutions,
    }
    return exported, manifest


def write_877_records(
    records: List[Dict[str, Any]],
    manifest: Dict[str, Any],
    output_jsonl: Path,
    manifest_path: Optional[Path] = None,
) -> Dict[str, Any]:
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_jsonl.with_name(output_jsonl.name + ".partial")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(tmp, output_jsonl)

    full_manifest = dict(manifest)
    full_manifest["records_jsonl"] = str(output_jsonl)
    full_manifest["records_sha256"] = _sha256(output_jsonl)
    if manifest_path is not None:
        m_tmp = manifest_path.with_name(manifest_path.name + ".partial")
        m_tmp.write_text(json.dumps(full_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(m_tmp, manifest_path)
    return full_manifest


def main() -> None:
    pkg = Path(__file__).resolve().parents[1]
    from src.common import DATA_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, default=DATA_ROOT / "inputs" / "independent_test.tsv")
    parser.add_argument("--windows", type=Path, default=DATA_ROOT / "inputs" / "graph" / "windows" / "windows_93.jsonl.gz")
    parser.add_argument("--annotations", type=Path, default=DATA_ROOT / "annotations13" / "annotations_93.csv")
    parser.add_argument("--predictions", type=Path, default=DATA_ROOT / "inputs" / "reference" / "predictions.csv")
    parser.add_argument("--protocol", type=Path, default=pkg / "protocol.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=None)
    args = parser.parse_args()

    records, manifest = export_877_records(
        cohort_path=args.cohort,
        windows_path=args.windows,
        annotations_path=args.annotations,
        predictions_path=args.predictions,
        protocol_path=args.protocol,
    )
    full = write_877_records(records, manifest, args.output, args.manifest)
    print(json.dumps(full, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
