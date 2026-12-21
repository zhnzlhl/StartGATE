"""Persistent per-GPU worker for atomic per-record single-base substitution scanning."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import argparse
import gzip
import hashlib
import importlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

from src.scan_protocol import load_protocol
from src.scan_substitutions import scan_batch, validate_scan_record


IPC_PREFIX = "__WORKER_JSON__:"


def shard_paths(shards_dir: Path, dataset_row: int) -> Dict[str, Path]:
    stem = f"rec_{int(dataset_row):04d}"
    return {
        "jsonl_gz": shards_dir / f"{stem}.jsonl.gz",
        "meta_json": shards_dir / f"{stem}.meta.json",
    }


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _emit(payload: Dict[str, Any]) -> None:
    sys.stdout.write(IPC_PREFIX + json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
    sys.stdout.flush()


def _is_oom_error(exc: BaseException) -> bool:
    name = exc.__class__.__name__.lower()
    msg = str(exc).lower()
    return ("outofmemory" in name) or ("out of memory" in msg) or ("cuda error: out of memory" in msg)


def _load_adapter(spec: str, args: Any) -> Any:
    module_name, function_name = spec.split(":", 1)
    factory = getattr(importlib.import_module(module_name), function_name)
    return factory(args)


def _write_shard_atomic(
    shards_dir: Path,
    record: Dict[str, Any],
    rows: List[Dict[str, Any]],
    elapsed_sec: float,
    gpu_label: str,
    max_baseline_diff: float,
) -> Dict[str, Any]:
    if not rows:
        raise RuntimeError(f"scan_batch returned 0 substitution rows for dataset_row={record['dataset_row']}")
    baseline_margin = float(rows[0]["baseline_margin"])
    if not math.isfinite(baseline_margin):
        raise RuntimeError(f"non-finite baseline_margin={baseline_margin!r} for dataset_row={record['dataset_row']}")

    ref_prob = record.get("reference_probability")
    abs_diff: Any = None
    if ref_prob not in (None, ""):
        abs_diff = abs(baseline_margin - float(ref_prob))
        if max_baseline_diff > 0.0 and abs_diff > max_baseline_diff:
            raise RuntimeError(
                f"Baseline drift exceeded for dataset_row={record['dataset_row']} ({record['record_id']}): "
                f"live={baseline_margin:.8f}, ref={float(ref_prob):.8f}, abs_diff={abs_diff:.8e} > {max_baseline_diff:.8e}"
            )

    paths = shard_paths(shards_dir, int(record["dataset_row"]))
    gz_path = paths["jsonl_gz"]
    meta_path = paths["meta_json"]
    gz_tmp = gz_path.with_name(gz_path.name + ".partial")
    meta_tmp = meta_path.with_name(meta_path.name + ".partial")

    with gzip.open(gz_tmp, "wt", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
    os.replace(gz_tmp, gz_path)

    meta = {
        "status": "complete",
        "dataset_row": int(record["dataset_row"]),
        "record_id": str(record["record_id"]),
        "relation_group": str(record["relation_group"]),
        "label": int(record.get("label", record.get("Label", 0))),
        "representation_mode": str(record.get("representation_mode", "")),
        "baseline_margin": baseline_margin,
        "reference_probability": float(ref_prob) if ref_prob not in (None, "") else None,
        "abs_diff": abs_diff,
        "n_substitutions": len(rows),
        "elapsed_sec": round(float(elapsed_sec), 4),
        "gpu_label": str(gpu_label),
        "shard_file": gz_path.name,
        "shard_sha256": _sha256(gz_path),
    }
    meta_tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(meta_tmp, meta_path)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records-jsonl", type=Path, required=True)
    parser.add_argument("--shards-dir", type=Path, required=True)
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
    parser.add_argument("--gpu-label", default="gpu")
    parser.add_argument("--max-baseline-diff", type=float, default=1e-4)
    parser.add_argument("--empty-cache-every", type=int, default=10)
    args = parser.parse_args()

    args.shards_dir.mkdir(parents=True, exist_ok=True)
    protocol = load_protocol(args.protocol)
    records_by_row: Dict[int, Dict[str, Any]] = {}
    with args.records_jsonl.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rec = json.loads(line)
            validate_scan_record(rec, protocol)
            records_by_row[int(rec["dataset_row"])] = rec

    try:
        model = _load_adapter(args.adapter, args)
    except BaseException as exc:
        code = 137 if _is_oom_error(exc) else 2
        _emit({
            "event": "oom" if code == 137 else "error",
            "stage": "init",
            "gpu_label": args.gpu_label,
            "error": repr(exc),
            "traceback": traceback.format_exc(),
        })
        sys.exit(code)

    _emit({
        "event": "ready",
        "pid": os.getpid(),
        "device": args.device,
        "gpu_label": args.gpu_label,
        "records_loaded": len(records_by_row),
    })

    processed = 0
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        task = json.loads(line)
        cmd = task.get("cmd")
        if cmd == "stop":
            _emit({"event": "stopped", "gpu_label": args.gpu_label, "processed": processed})
            return
        if cmd != "scan":
            _emit({"event": "error", "error": f"unknown command: {cmd!r}"})
            sys.exit(3)

        row_id = int(task["dataset_row"])
        record = records_by_row[row_id]
        t0 = time.perf_counter()
        try:
            rows = scan_batch(model, [record], device=args.device, protocol=protocol)
            elapsed = time.perf_counter() - t0
            meta = _write_shard_atomic(
                shards_dir=args.shards_dir,
                record=record,
                rows=rows,
                elapsed_sec=elapsed,
                gpu_label=args.gpu_label,
                max_baseline_diff=float(args.max_baseline_diff),
            )
            processed += 1
            if args.empty_cache_every > 0 and processed % args.empty_cache_every == 0:
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
            _emit({
                "event": "done",
                "dataset_row": row_id,
                "record_id": meta["record_id"],
                "n_substitutions": meta["n_substitutions"],
                "abs_diff": meta["abs_diff"],
                "elapsed_sec": meta["elapsed_sec"],
                "gpu_label": args.gpu_label,
            })
        except BaseException as exc:
            is_oom = _is_oom_error(exc)
            _emit({
                "event": "oom" if is_oom else "error",
                "stage": "scan",
                "dataset_row": row_id,
                "record_id": record.get("record_id"),
                "gpu_label": args.gpu_label,
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            })
            sys.exit(137 if is_oom else 1)


if __name__ == "__main__":
    main()
