"""Summarize single-base substitution sensitivities by record and position (with trinucleotide context carried)."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import csv
import gzip
import json
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Mapping, Sequence


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if isfinite(result) else None


def _position(row: Mapping[str, Any]) -> int:
    for key in ("position_index", "position", "window_position"):
        if key in row and row[key] not in (None, ""):
            return int(row[key])
    raise KeyError("substitution row has no position_index")


def _row_delta(row: Mapping[str, Any]) -> float | None:
    value = _number(row.get("delta_margin"))
    if value is not None:
        return value
    baseline = _number(row.get("baseline_margin"))
    substituted = _number(row.get("substituted_margin"))
    if baseline is None or substituted is None:
        return None
    return baseline - substituted


def select_top10(position_scores: Iterable[Mapping[str, Any]], k: int = 10) -> list[dict[str, Any]]:
    candidates = []
    for row in position_scores:
        if _as_bool(row.get("protected", False)):
            continue
        sensitivity = _number(row.get("sensitivity"))
        if sensitivity is None:
            continue
        item = dict(row)
        item["position_index"] = _position(item)
        item["sensitivity"] = sensitivity
        candidates.append(item)
    candidates.sort(key=lambda x: (-float(x["sensitivity"]), int(x["position_index"])))
    return candidates[: max(0, int(k))]


def summarize_record(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = [dict(row) for row in rows]
    if not rows:
        return {"record_id": None, "positions": [], "top10": [], "coverage": {"rows": 0}}
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[_position(row)].append(row)
    position_scores: list[dict[str, Any]] = []
    missing: Counter[str] = Counter()
    protected_positions: list[int] = []
    for position in sorted(grouped):
        variants = grouped[position]
        protected = any(_as_bool(v.get("protected", False)) for v in variants)
        reason = next((str(v.get("protection_reason")) for v in variants if v.get("protection_reason")), "")
        deltas = [_row_delta(v) for v in variants if not _as_bool(v.get("protected", False))]
        deltas = [v for v in deltas if v is not None]
        expected = 3 if not protected else 0
        if protected:
            protected_positions.append(position)
        if not protected and len(deltas) < 3:
            missing[reason or "incomplete_substitution_triplet"] += 1
        signed = mean(deltas) if deltas else None
        sensitivity = mean(abs(v) for v in deltas) if deltas else None
        first = variants[0]
        tri = first.get("trinucleotide") or first.get("trinucleotide_background") or first.get("context")
        position_scores.append({
            "position_index": position,
            "signed_position": first.get("signed_position"),
            "transcript_position": first.get("transcript_position", first.get("transcript_index")),
            "reference_base": first.get("reference_base"),
            "trinucleotide": tri,
            "trinucleotide_background": tri,
            "sensitivity": sensitivity,
            "signed_delta_mean": signed,
            "n_substitutions": len(deltas),
            "expected_substitutions": expected,
            "protected": protected,
            "protection_reason": reason,
        })
    top = select_top10(position_scores)
    first = rows[0]
    return {
        "record_id": first.get("record_id", first.get("dataset_row")),
        "relation_group": first.get("relation_group", first.get("group")),
        "dataset_scope": first.get("dataset_scope", first.get("partition")),
        "positions": position_scores,
        "top10": [int(x["position_index"]) for x in top],
        "top10_rows": top,
        "coverage": {
            "rows": len(rows),
            "positions": len(position_scores),
            "protected_positions": len(protected_positions),
            "protected_position_indices": protected_positions,
            "complete_triplets": sum(x["n_substitutions"] == 3 and not x["protected"] for x in position_scores),
            "missing_triplets": sum(missing.values()),
            "missing_reasons": dict(missing),
        },
    }


def aggregate_enrichment(record_summaries: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    summaries = [dict(x) for x in record_summaries]
    counts: Counter[int] = Counter()
    for summary in summaries:
        counts.update(int(p) for p in summary.get("top10", []))
    n = len(summaries)
    return [
        {"stratum": "all", "position_index": pos, "record_count": n, "top10_count": cnt, "top10_prevalence": cnt / n if n else None}
        for pos, cnt in sorted(counts.items())
    ]


def write_summary_tables(record_summaries: Sequence[Mapping[str, Any]], output_root: str | Path) -> dict[str, str]:
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    source = root / "record_summaries.jsonl"
    with source.open("w", encoding="utf-8", newline="\n") as handle:
        for row in record_summaries:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    flat = []
    for summary in record_summaries:
        for position in summary.get("positions", []):
            flat.append({"record_id": summary.get("record_id"), "relation_group": summary.get("relation_group"), **position})
    csv_path = root / "position_sensitivity.csv"
    gz_path = root / "position_sensitivity.csv.gz"
    if flat:
        fields = list(flat[0])
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(flat)
        with gzip.open(gz_path, "wt", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(flat)
    return {"record_summaries": str(source), "position_sensitivity": str(csv_path), "position_sensitivity_gz": str(gz_path)}


def summarize_from_file(substitutions_path: Path, output_root: Path) -> dict[str, Any]:
    opener = gzip.open if str(substitutions_path).endswith(".gz") else open
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    row_count = 0
    with opener(substitutions_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            row_count += 1
            grouped[str(row.get("record_id", row.get("dataset_row", "")))].append(row)
    summaries = [summarize_record(group) for _, group in sorted(grouped.items())]
    paths = write_summary_tables(summaries, output_root)
    enrichment = aggregate_enrichment(summaries)
    out = output_root / "top10_enrichment.json"
    out.write_text(json.dumps(enrichment, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"input_rows": row_count, "record_count": len(summaries), "outputs": {**paths, "top10_enrichment": str(out)}}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--substitutions-jsonl", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize_from_file(args.substitutions_jsonl, args.output_root), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
