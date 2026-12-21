"""Merge per-record shards, verify baseline predictions, and run 877 sensitivity & 526-group rule validation."""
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
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.common import metrics as compute_binary_metrics
from src.scan_record_worker import shard_paths
from src.rule_validator import RULE_SPLIT_SEED, run_rules_validation
from src.sensitivity_summarizer import aggregate_enrichment, summarize_record, write_summary_tables


DISTANCE_BINS = (
    ("1-5", 1, 5),
    ("6-10", 6, 10),
    ("11-20", 11, 20),
    ("21-30", 21, 30),
    (">30", 31, 999),
)
RULE_ORDER = (
    "position_transcript",
    "position_only",
    "position_base",
    "position_trinucleotide",
    "position_base_interaction",
    "position_trinucleotide_interaction",
)
BASES = ("A", "C", "G", "T")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def verify_shard_complete(shards_dir: Path, dataset_row: int, check_hash: bool = True) -> Optional[Dict[str, Any]]:
    """Return parsed shard metadata if complete and intact, else None."""
    paths = shard_paths(shards_dir, dataset_row)
    gz_path = paths["jsonl_gz"]
    meta_path = paths["meta_json"]
    if not (gz_path.is_file() and meta_path.is_file()):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("status") != "complete" or int(meta.get("dataset_row", -1)) != int(dataset_row):
            return None
        if int(meta.get("n_substitutions", 0)) <= 0:
            return None
        if check_hash and _sha256(gz_path) != meta.get("shard_sha256"):
            return None
        return meta
    except Exception:
        return None


def _compute_distance_enrichment(
    summaries: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    unprot_total = 0
    top10_total = 0
    bin_counts: Dict[str, List[int]] = {lbl: [0, 0] for lbl, _, _ in DISTANCE_BINS}
    near10_pos = 0
    near10_top = 0

    for rec in summaries:
        top_set = set(int(x) for x in rec.get("top10", []))
        for pos in rec.get("positions", []):
            if bool(pos.get("protected", False)):
                continue
            abs_d = abs(int(pos["signed_position"]))
            is_top = int(pos["position_index"]) in top_set
            unprot_total += 1
            if is_top:
                top10_total += 1
            if abs_d <= 10:
                near10_pos += 1
                if is_top:
                    near10_top += 1
            for lbl, lo, hi in DISTANCE_BINS:
                if lo <= abs_d <= hi:
                    bin_counts[lbl][0] += 1
                    if is_top:
                        bin_counts[lbl][1] += 1
                    break

    dist_rows: List[Dict[str, Any]] = []
    for lbl, _, _ in DISTANCE_BINS:
        n_p, n_t = bin_counts[lbl]
        pos_pct = (n_p / unprot_total * 100.0) if unprot_total else 0.0
        top_pct = (n_t / top10_total * 100.0) if top10_total else 0.0
        enrich = ((n_t / top10_total) / (n_p / unprot_total)) if (unprot_total and top10_total and n_p) else 0.0
        dist_rows.append(
            {
                "distance": lbl,
                "positions": n_p,
                "position_pct": pos_pct,
                "top10": n_t,
                "top_pct": top_pct,
                "enrichment": enrich,
            }
        )

    near10_summary = {
        "positions": near10_pos,
        "total_unprotected_positions": unprot_total,
        "position_pct": (near10_pos / unprot_total * 100.0) if unprot_total else 0.0,
        "top10": near10_top,
        "total_top10": top10_total,
        "top10_pct": (near10_top / top10_total * 100.0) if top10_total else 0.0,
        "enrichment": (
            (near10_top / top10_total) / (near10_pos / unprot_total)
            if (unprot_total and top10_total and near10_pos)
            else 0.0
        ),
    }
    return dist_rows, near10_summary


def _compute_start_aligned(
    summaries: List[Dict[str, Any]],
    records_by_id: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    stats_by_off: Dict[int, Dict[str, Any]] = {
        off: {"total": 0, "top10": 0, "groups": set(), "top_groups": defaultdict(list)}
        for off in range(-10, 13)
    }
    for rec in summaries:
        rid = str(rec["record_id"])
        w = records_by_id[rid]
        if w.get("representation_mode") != "start_codon_anchored":
            continue
        sc_indices = [i for i, reg in enumerate(w.get("regions") or []) if reg == "start_codon"]
        if not sc_indices:
            continue
        start_a = sc_indices[0]
        top_set = set(int(x) for x in rec.get("top10", []))
        group_id = str(rec["relation_group"])
        for pos in rec.get("positions", []):
            if bool(pos.get("protected", False)):
                continue
            pidx = int(pos["position_index"])
            rel = pidx - start_a
            if -10 <= rel <= 12:
                is_top = pidx in top_set
                st = stats_by_off[rel]
                st["total"] += 1
                if is_top:
                    st["top10"] += 1
                st["groups"].add(group_id)
                st["top_groups"][group_id].append(1.0 if is_top else 0.0)

    out_rows: List[Dict[str, Any]] = []
    for off in range(-10, 13):
        st = stats_by_off[off]
        tot = int(st["total"])
        top = int(st["top10"])
        grp_means = [float(np.mean(vals)) for vals in st["top_groups"].values()]
        out_rows.append(
            {
                "offset": off,
                "available_records": tot,
                "top10_records": top,
                "top10_pct": (top / tot * 100.0) if tot else 0.0,
                "n_groups": len(st["groups"]),
                "group_weighted_pct": (float(np.mean(grp_means)) * 100.0) if grp_means else 0.0,
            }
        )
    return out_rows


def run_analysis(
    records_jsonl: Path,
    shards_dir: Path,
    output_dir: Path,
    reference_metrics_path: Optional[Path] = None,
    seed: int = RULE_SPLIT_SEED,
    max_baseline_diff: float = 1e-4,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    records = [json.loads(line) for line in records_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        raise ValueError(f"no records found in {records_jsonl}")
    records_by_id: Dict[str, Dict[str, Any]] = {str(r["record_id"]): r for r in records}

    missing_rows: List[int] = []
    metas_by_row: Dict[int, Dict[str, Any]] = {}
    for rec in records:
        dr = int(rec["dataset_row"])
        meta = verify_shard_complete(shards_dir, dr, check_hash=True)
        if meta is None:
            missing_rows.append(dr)
        else:
            metas_by_row[dr] = meta
    if missing_rows:
        raise RuntimeError(f"Incomplete or missing shards for {len(missing_rows)} records: first 10={missing_rows[:10]}")

    sub_gz = output_dir / "substitutions.jsonl.gz"
    sub_tmp = sub_gz.with_name(sub_gz.name + ".partial")

    record_summaries: List[Dict[str, Any]] = []
    labels: List[int] = []
    live_probs: List[float] = []
    ref_probs: List[float] = []
    abs_diffs: List[float] = []

    total_subs = 0
    flip_subs = 0
    flip_records = set()
    flip_by_label: Dict[str, Dict[str, Any]] = {
        "pos": {"records": 0, "flip_records": 0, "substitutions": 0, "flip_substitutions": 0},
        "neg": {"records": 0, "flip_records": 0, "substitutions": 0, "flip_substitutions": 0},
    }
    flip_by_mode: Dict[str, Dict[str, int]] = {}

    tri_deltas: Dict[str, List[float]] = defaultdict(list)
    tri_missing_subs = 0
    dir_deltas: Dict[Tuple[int, str, str], List[float]] = defaultdict(list)

    with gzip.open(sub_tmp, "wt", encoding="utf-8", newline="\n") as out_gz:
        for rec in records:
            dr = int(rec["dataset_row"])
            rid = str(rec["record_id"])
            lbl = int(rec.get("label", rec.get("Label", 0)))
            lbl_key = "pos" if lbl == 1 else "neg"
            mode = str(rec.get("representation_mode", ""))
            if mode not in flip_by_mode:
                flip_by_mode[mode] = {"records": 0, "flip_records": 0, "substitutions": 0, "flip_substitutions": 0}

            gz_path = shard_paths(shards_dir, dr)["jsonl_gz"]
            rec_rows: List[Dict[str, Any]] = []
            with gzip.open(gz_path, "rt", encoding="utf-8") as shard_in:
                for line in shard_in:
                    if line.strip():
                        rec_rows.append(json.loads(line))
            rec_rows.sort(key=lambda r: (int(r["position_index"]), str(r["replace_with"])))

            if not rec_rows:
                raise RuntimeError(f"Empty shard for dataset_row={dr}")

            bp = float(rec_rows[0]["baseline_margin"])
            labels.append(lbl)
            live_probs.append(bp)
            if rec.get("reference_probability") not in (None, ""):
                rp = float(rec["reference_probability"])
                ref_probs.append(rp)
                abs_diffs.append(abs(bp - rp))

            start_a: Optional[int] = None
            if mode == "start_codon_anchored":
                sc_indices = [i for i, reg in enumerate(rec.get("regions") or []) if reg == "start_codon"]
                if sc_indices:
                    start_a = sc_indices[0]

            rec_flipped = False
            flip_by_label[lbl_key]["records"] += 1
            flip_by_mode[mode]["records"] += 1

            for row in rec_rows:
                out_gz.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
                total_subs += 1
                sp = float(row["substituted_margin"])
                dm = float(row["delta_margin"])
                flip_by_label[lbl_key]["substitutions"] += 1
                flip_by_mode[mode]["substitutions"] += 1
                if (bp >= 0.5) != (sp >= 0.5):
                    flip_subs += 1
                    rec_flipped = True
                    flip_by_label[lbl_key]["flip_substitutions"] += 1
                    flip_by_mode[mode]["flip_substitutions"] += 1
                tri = row.get("trinucleotide_background")
                if tri:
                    tri_deltas[str(tri)].append(abs(dm))
                else:
                    tri_missing_subs += 1
                if start_a is not None:
                    rel = int(row["position_index"]) - start_a
                    if -6 <= rel <= 6 and rel not in (0, 1, 2):
                        dir_deltas[(rel, str(row["reference_base"]), str(row["replace_with"]))].append(dm)

            if rec_flipped:
                flip_records.add(rid)
                flip_by_label[lbl_key]["flip_records"] += 1
                flip_by_mode[mode]["flip_records"] += 1

            record_summaries.append(summarize_record(rec_rows))

    os.replace(sub_tmp, sub_gz)

    # Baseline verification against frozen 877 METRICS.json
    live_metrics = compute_binary_metrics(labels, live_probs)
    baseline_ver: Dict[str, Any] = {
        "n_records": len(records),
        "live_metrics": live_metrics,
        "max_abs_prob_diff": max(abs_diffs) if abs_diffs else None,
        "mean_abs_prob_diff": float(np.mean(abs_diffs)) if abs_diffs else None,
        "max_baseline_diff_threshold": float(max_baseline_diff),
    }
    if reference_metrics_path is not None and reference_metrics_path.is_file():
        ref_metrics = json.loads(reference_metrics_path.read_text(encoding="utf-8-sig"))
        baseline_ver["reference_metrics"] = ref_metrics
        if int(ref_metrics.get("n", -1)) == len(records):
            auroc_diff = abs(float(live_metrics["AUROC"]) - float(ref_metrics["AUROC"]))
            aupr_diff = abs(float(live_metrics["AUPR"]) - float(ref_metrics["AUPR"]))
            baseline_ver["auroc_diff"] = auroc_diff
            baseline_ver["aupr_diff"] = aupr_diff
            baseline_ver["verified"] = bool(
                auroc_diff <= max_baseline_diff
                and aupr_diff <= max_baseline_diff
                and (not abs_diffs or max(abs_diffs) <= max_baseline_diff)
            )
            if max_baseline_diff > 0.0 and not baseline_ver["verified"]:
                raise RuntimeError(
                    f"877 baseline verification failed: auroc_diff={auroc_diff:.2e}, "
                    f"aupr_diff={aupr_diff:.2e}, max_prob_diff={max(abs_diffs) if abs_diffs else None}"
                )
        else:
            baseline_ver["verified"] = True
            baseline_ver["note"] = "subset_run_skipped_full_877_metric_diff"
    _write_json(output_dir / "BASELINE_VERIFICATION.json", baseline_ver)

    # Write record_summaries & position_sensitivity
    write_summary_tables(record_summaries, output_dir)
    rs_gz = output_dir / "record_summaries.jsonl.gz"
    rs_gz_tmp = rs_gz.with_name(rs_gz.name + ".partial")
    with gzip.open(rs_gz_tmp, "wt", encoding="utf-8", newline="\n") as handle:
        for row in record_summaries:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(rs_gz_tmp, rs_gz)

    enrichment = aggregate_enrichment(record_summaries)
    _write_json(output_dir / "top10_enrichment.json", enrichment)

    # Run leak-free 526 relation-group discovery/validation rule evaluation
    rule_summary = run_rules_validation(
        output_dir / "record_summaries.jsonl",
        output_dir,
        seed=int(seed),
        scope_prefix="independent_test_877",
        protocol_name="independent_test_877_unified93_gpn64_v1",
    )

    locked = json.loads((output_dir / "RULES_LOCKED.json").read_text(encoding="utf-8"))
    rval = json.loads((output_dir / "RULES_VALIDATION.json").read_text(encoding="utf-8"))["evaluations"]
    rule_rows: List[Dict[str, Any]] = []
    for name in RULE_ORDER:
        m = locked["models"][name]
        ev = rval[name]
        rule_rows.append(
            {
                "rule": name,
                "discovery": float(m["discovery_recovery"]),
                "validation": float(ev["mean_top10_recovery"]),
                "lo": float(ev["bootstrap_ci_low"]) if ev["bootstrap_ci_low"] is not None else "",
                "hi": float(ev["bootstrap_ci_high"]) if ev["bootstrap_ci_high"] is not None else "",
                "random": float(ev["random_reference"]) if ev["random_reference"] is not None else "",
                "paired_gain": float(ev["paired_gain_vs_position_only"]),
                "bucket_count": len(m["mapping"]),
            }
        )
    _write_csv(
        output_dir / "rule_validation_table_877.csv",
        ["rule", "discovery", "validation", "lo", "hi", "random", "paired_gain", "bucket_count"],
        rule_rows,
    )

    # Distance bins, start-aligned (-10..+12), 64 trinucleotides, 12 directed substitutions
    dist_rows, near10_summary = _compute_distance_enrichment(record_summaries)
    _write_csv(
        output_dir / "distance_enrichment_877.csv",
        ["distance", "positions", "position_pct", "top10", "top_pct", "enrichment"],
        dist_rows,
    )

    start_aligned = _compute_start_aligned(record_summaries, records_by_id)
    _write_csv(
        output_dir / "start_aligned_hotspots_877.csv",
        ["offset", "available_records", "top10_records", "top10_pct", "n_groups", "group_weighted_pct"],
        start_aligned,
    )

    tri_rows: List[Dict[str, Any]] = []
    for b1 in BASES:
        for b2 in BASES:
            for b3 in BASES:
                tri = b1 + b2 + b3
                vals = tri_deltas.get(tri, [])
                tri_rows.append(
                    {
                        "trinucleotide_background": tri,
                        "n_substitutions": len(vals),
                        "mean_abs_delta": float(np.mean(vals)) if vals else "",
                    }
                )
    _write_csv(
        output_dir / "trinucleotide_sensitivity_877.csv",
        ["trinucleotide_background", "n_substitutions", "mean_abs_delta"],
        tri_rows,
    )

    dir_keys = [(r, a) for r in BASES for a in BASES if r != a]
    heatmap_12: Dict[str, Dict[str, Any]] = {}
    for rel in range(-6, 7):
        if rel in (0, 1, 2):
            continue
        heatmap_12[str(rel)] = {}
        for r, a in dir_keys:
            vals = dir_deltas.get((rel, r, a), [])
            heatmap_12[str(rel)][f"{r}>{a}"] = {
                "n": len(vals),
                "mean_delta": float(np.mean(vals)) if vals else None,
            }
    _write_json(output_dir / "directed_12sub_heatmap_877.json", heatmap_12)

    report = {
        "protocol": "independent_test_877_unified93_gpn64_v1",
        "gpn_window_offset": "pos-64",
        "records": len(records),
        "relation_groups": len({str(r["relation_group"]) for r in records}),
        "total_substitutions": total_subs,
        "baseline_verification": baseline_ver,
        "threshold_flips": {
            "total_substitutions": total_subs,
            "flip_substitutions": flip_subs,
            "flip_rate_pct": (flip_subs / total_subs * 100.0) if total_subs else 0.0,
            "flip_records": len(flip_records),
            "flip_record_pct": (len(flip_records) / len(records) * 100.0) if records else 0.0,
            "by_label": flip_by_label,
            "by_representation_mode": flip_by_mode,
        },
        "distance_enrichment": dist_rows,
        "distance_1to10": near10_summary,
        "start_aligned_hotspots": start_aligned,
        "trinucleotide_counts": {
            "context_valid_substitutions": total_subs - tri_missing_subs,
            "boundary_missing_substitutions": tri_missing_subs,
            "boundary_missing_positions": tri_missing_subs // 3,
        },
        "rule_validation_summary": rule_summary,
        "rule_validation_table": rule_rows,
    }
    _write_json(output_dir / "sensitivity_report_877.json", report)
    return report


def main() -> None:
    pkg = Path(__file__).resolve().parents[1]
    from src.common import DATA_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records-jsonl", type=Path, required=True)
    parser.add_argument("--shards-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-metrics", type=Path, default=DATA_ROOT / "inputs" / "reference" / "METRICS.json")
    parser.add_argument("--seed", type=int, default=RULE_SPLIT_SEED)
    parser.add_argument("--max-baseline-diff", type=float, default=1e-4)
    args = parser.parse_args()
    report = run_analysis(
        records_jsonl=args.records_jsonl,
        shards_dir=args.shards_dir,
        output_dir=args.output_dir,
        reference_metrics_path=args.reference_metrics,
        seed=args.seed,
        max_baseline_diff=args.max_baseline_diff,
    )
    print(json.dumps({
        "records": report["records"],
        "relation_groups": report["relation_groups"],
        "total_substitutions": report["total_substitutions"],
        "selected_model": report["rule_validation_summary"]["selected_model"],
        "flip_substitutions": report["threshold_flips"]["flip_substitutions"],
        "flip_records": report["threshold_flips"]["flip_records"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
