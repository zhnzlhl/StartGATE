"""Relation-group rule split & discovery/validation rule evaluation for unified 93 bp scans."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import csv
import gzip
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence


RULE_SPLIT_SEED = 20230227
RULE_TERMS = (
    ("position_only", ("genomic_relative_position",)),
    ("position_transcript", ("genomic_relative_position", "transcript_relative_position")),
    ("position_base", ("genomic_relative_position", "original_base")),
    ("position_trinucleotide", ("genomic_relative_position", "trinucleotide_background")),
    ("position_base_interaction", ("position_base_interactions",)),
    ("position_trinucleotide_interaction", ("position_trinucleotide_interactions",)),
)


def _relation(row: Mapping[str, Any]) -> str:
    return str(row.get("relation_group", row.get("group")))


def make_rule_split(rows: Sequence[Mapping[str, Any]], seed: int = RULE_SPLIT_SEED):
    records = [dict(x) for x in rows]
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        groups[_relation(row)].append(row)
    order = list(groups)
    random.Random(int(seed)).shuffle(order)
    target = len(records) / 2.0
    discovery_groups: list[str] = []
    count = 0
    for group in order:
        if count < target or not discovery_groups:
            discovery_groups.append(group)
            count += len(groups[group])
    discovery_set = set(discovery_groups)
    discovery = [row for row in records if _relation(row) in discovery_set]
    validation = [row for row in records if _relation(row) not in discovery_set]
    return discovery, validation


def split_records(input_jsonl: Path, discovery_jsonl: Path, validation_jsonl: Path, seed: int = RULE_SPLIT_SEED) -> dict[str, Any]:
    rows = [json.loads(line) for line in input_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    discovery, validation = make_rule_split(rows, seed=int(seed))
    for path, items in ((discovery_jsonl, discovery), (validation_jsonl, validation)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for item in items:
                handle.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
        gz_path = path.with_suffix(".jsonl.gz")
        with gzip.open(gz_path, "wt", encoding="utf-8", newline="\n") as handle:
            for item in items:
                handle.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
    groups = {
        "discovery": sorted({_relation(r) for r in discovery}),
        "validation": sorted({_relation(r) for r in validation}),
    }
    if set(groups["discovery"]) & set(groups["validation"]):
        raise ValueError("relation group overlap between discovery and validation")
    manifest = {
        "rule_split_seed": int(seed),
        "input_rows": len(rows),
        "discovery_rows": len(discovery),
        "validation_rows": len(validation),
        "discovery_relation_groups": groups["discovery"],
        "validation_relation_groups": groups["validation"],
    }
    (discovery_jsonl.with_name("RULE_SPLIT.json")).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def _context(row: Mapping[str, Any]) -> str | None:
    value = row.get("trinucleotide", row.get("trinucleotide_background", row.get("context")))
    if value not in (None, ""):
        return str(value).upper()
    return None


def _value(row: Mapping[str, Any], term: str) -> Any:
    if term == "genomic_relative_position":
        return row.get("signed_position", row.get("position_index"))
    if term == "transcript_relative_position":
        return row.get("transcript_position", row.get("transcript_index", row.get("transcript_relative_position")))
    if term == "original_base":
        return row.get("reference_base", row.get("original_base", row.get("Ref")))
    if term == "trinucleotide_background":
        return _context(row)
    if term == "position_base_interactions":
        return (_value(row, "genomic_relative_position"), _value(row, "original_base"))
    if term == "position_trinucleotide_interactions":
        return (_value(row, "genomic_relative_position"), _value(row, "trinucleotide_background"))
    raise KeyError(term)


def _feature_key(row: Mapping[str, Any], terms: Sequence[str]) -> tuple[Any, ...] | None:
    values = tuple(_value(row, term) for term in terms)
    if any(value in (None, "") for value in values):
        return None
    return values


def _target(row: Mapping[str, Any]) -> float | None:
    for key in ("target", "target_value", "sensitivity"):
        if key in row and row[key] not in (None, ""):
            val = float(row[key])
            if key in {"target", "target_value"} and val in (0.0, 1.0):
                return val
            return val
    return None


def _flatten(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    flat: list[dict[str, Any]] = []
    for record in records:
        if isinstance(record.get("positions"), list):
            top = {int(x) for x in record.get("top10", [])}
            for position in record["positions"]:
                row = dict(position)
                row.update({k: record.get(k) for k in ("record_id", "relation_group", "dataset_scope")})
                row["target"] = 1.0 if int(row.get("position_index")) in top else _target(row)
                flat.append(row)
        else:
            flat.append(dict(record))
    return flat


def _source_hash(rows: Sequence[Mapping[str, Any]]) -> str:
    payload = "\n".join(json.dumps(dict(row), sort_keys=True, ensure_ascii=False, default=str) for row in rows)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _record_recoveries(rows: Sequence[Mapping[str, Any]], model: Mapping[str, Any]) -> list[float]:
    groups: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if bool(row.get("protected", False)):
            continue
        groups[row.get("record_id", "__single__")].append(dict(row))
    values = []
    for candidates in groups.values():
        if not candidates:
            continue
        actual = {int(r["position_index"]) for r in candidates if r.get("target") == 1 or bool(r.get("is_top10", False))}
        if not actual:
            ranked = sorted(candidates, key=lambda r: (-float(_target(r) or 0), int(r["position_index"])))
            actual = {int(r["position_index"]) for r in ranked[:10]}
        scored = []
        for row in candidates:
            key = _feature_key(row, model["terms"])
            score = model["mapping"].get(str(key), model["global_mean"]) if key is not None else model["global_mean"]
            scored.append((float(score), -int(row["position_index"]), int(row["position_index"])))
        predicted = {item[2] for item in sorted(scored, reverse=True)[: min(10, len(scored))]}
        values.append(len(actual & predicted) / max(1, len(actual)))
    return values


def _bootstrap_interval(values: Sequence[float], seed: int = RULE_SPLIT_SEED, rounds: int = 1000) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    rng = random.Random(int(seed))
    means = []
    for _ in range(int(rounds)):
        sample = [values[rng.randrange(len(values))] for _ in values]
        means.append(sum(sample) / len(sample))
    means.sort()
    return means[int(0.025 * len(means))], means[int(0.975 * len(means))]


def fit_rule_models(discovery_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    rows = _flatten(discovery_rows)
    models: dict[str, dict[str, Any]] = {}
    for name, terms in RULE_TERMS:
        buckets: dict[str, list[float]] = defaultdict(list)
        targets = []
        for row in rows:
            value = _target(row)
            if value is None:
                continue
            targets.append(float(value))
            key = _feature_key(row, terms)
            if key is not None:
                buckets[str(key)].append(float(value))
        global_mean = float(mean(targets)) if targets else 0.0
        model = {
            "name": name,
            "terms": list(terms),
            "global_mean": global_mean,
            "mapping": {k: float(mean(v)) for k, v in buckets.items()},
        }
        recs = _record_recoveries(rows, model)
        model["discovery_recovery"] = float(mean(recs)) if recs else 0.0
        models[name] = model
    selected = max(models.values(), key=lambda m: (m["discovery_recovery"], -list(models).index(m["name"])))
    return {
        "rule_split_seed": RULE_SPLIT_SEED,
        "discovery_sha256": _source_hash(rows),
        "models": models,
        "selected_model": selected["name"],
        "selected_terms": selected["terms"],
    }


def evaluate_locked_rules(rule_models: Mapping[str, Any], validation_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    rows = _flatten(validation_rows)
    model_map = rule_models.get("models", rule_models)
    evaluations = {}
    position_only_recovery = None
    for name, model in model_map.items():
        values = _record_recoveries(rows, model)
        recovery = float(mean(values)) if values else 0.0
        ci_low, ci_high = _bootstrap_interval(values, rule_models.get("rule_split_seed", RULE_SPLIT_SEED))
        per_record = defaultdict(set)
        for row in rows:
            if not bool(row.get("protected", False)):
                per_record[row.get("record_id", "__single__")].add(int(row["position_index"]))
        rand_ref = mean(min(1.0, 10.0 / len(v)) for v in per_record.values()) if per_record else None
        evaluations[name] = {
            "n_records": len(per_record),
            "mean_top10_recovery": recovery,
            "bootstrap_ci_low": ci_low,
            "bootstrap_ci_high": ci_high,
            "random_reference": rand_ref,
            "terms": list(model["terms"]),
        }
        if name == "position_only":
            position_only_recovery = recovery
    if position_only_recovery is not None:
        for ev in evaluations.values():
            ev["paired_gain_vs_position_only"] = ev["mean_top10_recovery"] - position_only_recovery
    return {
        "selected_model": rule_models.get("selected_model"),
        "n_rows": len(rows),
        "evaluations": evaluations,
        "locked": True,
        "discovery_sha256": rule_models.get("discovery_sha256"),
        "rule_split_seed": rule_models.get("rule_split_seed", RULE_SPLIT_SEED),
    }


def run_rules_validation(
    record_summaries_jsonl: Path,
    output_dir: Path,
    seed: int = RULE_SPLIT_SEED,
    scope_prefix: str = "independent_test_877",
    protocol_name: str = "independent_test_877_unified_symmetric_codon_93_v1",
) -> dict[str, Any]:
    discovery_jsonl = output_dir / "discovery.jsonl"
    validation_jsonl = output_dir / "validation.jsonl"
    split_manifest = split_records(record_summaries_jsonl, discovery_jsonl, validation_jsonl, seed=seed)
    discovery = [json.loads(line) for line in discovery_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    validation = [json.loads(line) for line in validation_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Cross-check exact disjointness
    d_groups = {str(r["relation_group"]) for r in discovery}
    v_groups = {str(r["relation_group"]) for r in validation}
    if d_groups & v_groups:
        raise ValueError("relation group leaked across discovery and validation")
    models = fit_rule_models(discovery)
    val_eval = evaluate_locked_rules(models, validation)

    locked_payload = dict(models)
    locked_payload.update({
        "evaluation_counts": {
            f"{scope_prefix}_discovery": len(discovery),
            f"{scope_prefix}_validation": len(validation),
        },
        "locked": True,
        "validation_sha256": _source_hash(_flatten(validation)),
    })
    (output_dir / "RULES_LOCKED.json").write_text(
        json.dumps(locked_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "RULES_VALIDATION.json").write_text(
        json.dumps(val_eval, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # Write scan_coverage.csv & summary.json matching StartGATE release format
    all_summaries = discovery + validation
    all_summaries.sort(key=lambda r: str(r["record_id"]))
    discovery_ids = {str(r["record_id"]) for r in discovery}
    cov_rows = []
    for s in all_summaries:
        cov = s["coverage"]
        cov_rows.append({
            "record_id": s["record_id"],
            "relation_group": s["relation_group"],
            "rule_split": "discovery" if str(s["record_id"]) in discovery_ids else "validation",
            "eligible_positions": int(cov["complete_triplets"]),
            "single_base_substitutions": int(cov["rows"]),
        })
    cov_path = output_dir / "scan_coverage.csv"
    with cov_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cov_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(cov_rows)

    summary_payload = {
        "protocol": protocol_name,
        "scope_prefix": scope_prefix,
        "rule_split_seed": int(seed),
        "split_manifest": split_manifest,
        "total_records": len(all_summaries),
        "total_eligible_positions": sum(r["eligible_positions"] for r in cov_rows),
        "total_substitutions": sum(r["single_base_substitutions"] for r in cov_rows),
        "selected_model": models["selected_model"],
        "validation_evaluations": val_eval["evaluations"],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary_payload


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-summaries", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=RULE_SPLIT_SEED)
    parser.add_argument("--scope-prefix", default="independent_test_877")
    parser.add_argument("--protocol-name", default="independent_test_877_unified_symmetric_codon_93_v1")
    args = parser.parse_args()
    print(
        json.dumps(
            run_rules_validation(
                args.record_summaries,
                args.output_dir,
                args.seed,
                scope_prefix=args.scope_prefix,
                protocol_name=args.protocol_name,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
