"""Multi-GPU orchestrator for 877 independent test set single-base substitution scanning & rule validation."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import argparse
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.common import DATA_ROOT, project_python_files
from src.scan877_analyzer import run_analysis, verify_shard_complete
from src.scan_export_test877 import export_877_records, write_877_records
from src.checkpoint_verifier import load_final_config
from src.gpu_scheduler import DEFAULT_MIN_FREE_GB, format_gpu_report, parse_gpu_tokens, select_gpus
from src.scan_record_worker import IPC_PREFIX


PKG = Path(__file__).resolve().parents[1]
REQUIRED_CKPT_FILES = ("model.pt", "normalization.json", "FIT.json")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def resolve_checkpoint(checkpoint: Optional[Path], retrain_results: Optional[Path]) -> Path:
    """Resolve frozen unified-93 refit checkpoint across live & bundle layouts."""
    candidates: List[Path] = []
    if checkpoint is not None:
        candidates.append(checkpoint)
    if retrain_results is not None:
        candidates.extend(
            [
                retrain_results / "final" / "startgate" / "final" / "refit",
                retrain_results / "download_bundle_all" / "final" / "startgate" / "refit",
                retrain_results / "final" / "startgate" / "refit",
            ]
        )
    for cand in candidates:
        if ((cand / "model.pt").is_file() or (cand / "StartGATE_final_model.pt").is_file()) and (cand / "normalization.json").is_file() and (cand / "FIT.json").is_file():
            return cand
    searched = "\n  ".join(str(c) for c in candidates) if candidates else "<none>"
    raise FileNotFoundError(
        "Could not locate frozen StartGATE checkpoint (model.pt, normalization.json, FIT.json). Searched:\n  "
        + searched
    )


def _worker_env(gpu_id: Optional[int]) -> Dict[str, str]:
    env = os.environ.copy()
    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["PYTHONHASHSEED"] = "0"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(PKG) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def resolve_reference_outputs(
    reference_predictions: Optional[Path],
    reference_metrics: Optional[Path],
    retrain_results: Optional[Path],
) -> Tuple[Path, Path]:
    """Resolve fresh Stage 2 877 baseline predictions & METRICS.json (no stale static fallback)."""
    pred_path = reference_predictions
    met_path = reference_metrics
    if pred_path is None and retrain_results is not None:
        for base in (
            retrain_results / "final" / "startgate" / "final" / "independent_test",
            retrain_results / "final" / "startgate" / "independent_test",
        ):
            cand = base / "predictions.csv"
            if cand.is_file():
                pred_path = cand
                break
    if met_path is None and retrain_results is not None:
        for base in (
            retrain_results / "final" / "startgate" / "final" / "independent_test",
            retrain_results / "final" / "startgate" / "independent_test",
        ):
            cand = base / "METRICS.json"
            if cand.is_file():
                met_path = cand
                break
    if pred_path is None or not pred_path.is_file():
        raise FileNotFoundError(f"Could not locate reference 877 predictions.csv: {pred_path}")
    if met_path is None or not met_path.is_file():
        raise FileNotFoundError(f"Could not locate reference 877 METRICS.json: {met_path}")
    return pred_path, met_path


def check_environment(args: argparse.Namespace) -> Tuple[Path, Dict[str, Any]]:
    ckpt = resolve_checkpoint(args.checkpoint, args.retrain_results)
    ref_pred, ref_met = resolve_reference_outputs(args.reference_predictions, args.reference_metrics, args.retrain_results)
    required_paths = [
        (ckpt / "model.pt" if (ckpt / "model.pt").is_file() else ckpt / "StartGATE_final_model.pt"),
        ckpt / "normalization.json",
        ckpt / "FIT.json",
        args.fasta,
        Path(str(args.fasta) + ".fai"),
        args.gtf,
        args.msa,
        args.gpn_model,
        args.hyena_root,
        args.calm_root,
        args.calm_weights,
        PKG / "protocol.json",
        DATA_ROOT / "inputs" / "independent_test.tsv",
        DATA_ROOT / "inputs" / "graph" / "windows" / "windows_93.jsonl.gz",
        ref_pred,
        ref_met,
        DATA_ROOT / "annotations13" / "annotations_93.csv",
        DATA_ROOT / "annotations13" / "PREPARATION.json",
    ]
    missing = [str(p) for p in required_paths if not p.exists()]
    _require(not missing, "Missing required paths:\n  " + "\n  ".join(missing))

    load_final_config(ckpt)

    import numpy  # noqa: F401
    import sklearn  # noqa: F401
    import torch  # noqa: F401
    import torch_geometric  # noqa: F401
    import gpn.model  # noqa: F401
    import transformers  # noqa: F401

    gpu_plan = select_gpus(
        requested=parse_gpu_tokens(args.gpus),
        min_free_gb=args.min_free_gb,
        strict=args.strict_gpus,
    )
    print(f"[CHECK] Checkpoint: {ckpt}", flush=True)
    print(format_gpu_report(gpu_plan), flush=True)

    py_files = [
        str(p.relative_to(PKG))
        for p in project_python_files()
        if "__pycache__" not in p.parts
    ]
    subprocess.run([sys.executable, "-B", "-m", "py_compile", *py_files], cwd=str(PKG), check=True)
    subprocess.run(
        [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"],
        cwd=str(PKG), check=True,
    )
    print(f"[CHECK PASSED] 877 scan package ready. eligible_gpus={gpu_plan['eligible_gpus']}", flush=True)
    return ckpt, gpu_plan


def prepare_records(
    results_dir: Path,
    reference_predictions: Path,
) -> Tuple[Path, Path, Dict[str, Any]]:
    inputs_dir = results_dir / "inputs"
    records_jsonl = inputs_dir / "records_independent_test_877.jsonl"
    manifest_path = inputs_dir / "records_manifest_877.json"
    ref_pred_sha = _sha256(reference_predictions)
    if records_jsonl.is_file() and manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                manifest.get("records_sha256") == _sha256(records_jsonl)
                and manifest.get("reference_predictions_sha256") == ref_pred_sha
                and int(manifest.get("records", 0)) == 877
            ):
                return records_jsonl, manifest_path, manifest
        except Exception:
            pass

    records, manifest = export_877_records(
        cohort_path=DATA_ROOT / "inputs" / "independent_test.tsv",
        windows_path=DATA_ROOT / "inputs" / "graph" / "windows" / "windows_93.jsonl.gz",
        annotations_path=DATA_ROOT / "annotations13" / "annotations_93.csv",
        predictions_path=reference_predictions,
        protocol_path=PKG / "protocol.json",
    )
    manifest["reference_predictions_sha256"] = ref_pred_sha
    full_manifest = write_877_records(records, manifest, records_jsonl, manifest_path)
    print(
        f"[PREPARE] Exported {full_manifest['records']} records "
        f"({full_manifest['relation_groups']} relation groups, "
        f"expected_substitutions={full_manifest['expected_substitutions']})",
        flush=True,
    )
    return records_jsonl, manifest_path, full_manifest


def _read_worker_event(
    proc: subprocess.Popen,
    log_handle: Any,
) -> Optional[Dict[str, Any]]:
    assert proc.stdout is not None
    while True:
        line = proc.stdout.readline()
        if line == "":
            return None
        if line.startswith(IPC_PREFIX):
            return json.loads(line[len(IPC_PREFIX) :].strip())
        log_handle.write(line)
        log_handle.flush()


def run_worker_pool(
    records_jsonl: Path,
    shards_dir: Path,
    logs_dir: Path,
    worker_specs: List[Dict[str, Any]],
    checkpoint: Path,
    args: argparse.Namespace,
    expected_rows: Optional[List[int]] = None,
) -> Dict[str, Any]:
    shards_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    if expected_rows is None:
        expected_rows = [
            int(json.loads(line)["dataset_row"])
            for line in records_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    total_records = len(expected_rows)
    already_done = 0
    pending: "queue.Queue[int]" = queue.Queue()
    for row_id in expected_rows:
        if verify_shard_complete(shards_dir, row_id, check_hash=True) is not None:
            already_done += 1
        else:
            pending.put(row_id)

    print(
        f"[DISPATCH] total_records={total_records}, cached_complete={already_done}, remaining={pending.qsize()}, "
        f"workers={[w['label'] for w in worker_specs]}",
        flush=True,
    )
    if pending.empty():
        return {"total_records": total_records, "cached_complete": already_done, "newly_completed": 0, "retired_workers": []}

    lock = threading.Lock()
    state: Dict[str, Any] = {
        "done": already_done,
        "newly_completed": 0,
        "t0": time.perf_counter(),
        "retired_workers": [],
        "fatal_errors": [],
    }

    def _run_one_worker(spec: Dict[str, Any]) -> None:
        label = str(spec["label"])
        gpu_id = spec.get("gpu_id")
        device = str(spec["device"])
        log_path = logs_dir / f"worker_{label}.log"
        cmd = [
            sys.executable, "-u", "-B", str(PKG / "src/scan_record_worker.py"),
            "--records-jsonl", str(records_jsonl),
            "--shards-dir", str(shards_dir),
            "--adapter", str(args.adapter),
            "--checkpoint", str(checkpoint),
            "--fasta", str(args.fasta),
            "--msa", str(args.msa),
            "--gpn-model", str(args.gpn_model),
            "--hyena-root", str(args.hyena_root),
            "--calm-root", str(args.calm_root),
            "--calm-weights", str(args.calm_weights),
            "--protocol", str(PKG / "protocol.json"),
            "--device", device,
            "--hyena-device", str(args.hyena_device),
            "--gpu-label", label,
            "--max-baseline-diff", str(args.max_baseline_diff),
        ]
        env = _worker_env(gpu_id)
        with log_path.open("a", encoding="utf-8", newline="\n") as logf:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                cwd=str(PKG),
                env=env,
            )
            assert proc.stdin is not None
            current_row: Optional[int] = None
            try:
                ready = _read_worker_event(proc, logf)
                if ready is None or ready.get("event") != "ready":
                    rc = proc.wait()
                    with lock:
                        state["retired_workers"].append({"label": label, "stage": "init", "returncode": rc, "event": ready})
                    print(f"[WORKER RETIRED] {label} failed during init (rc={rc}, event={ready})", flush=True)
                    return

                print(f"[WORKER READY] {label} pid={ready.get('pid')} device={device}", flush=True)
                while True:
                    try:
                        current_row = pending.get_nowait()
                    except queue.Empty:
                        break
                    try:
                        proc.stdin.write(json.dumps({"cmd": "scan", "dataset_row": current_row}) + "\n")
                        proc.stdin.flush()
                        ev = _read_worker_event(proc, logf)
                    except BaseException as exc:
                        ev = {"event": "ipc_error", "error": repr(exc)}

                    if ev is not None and ev.get("event") == "done":
                        with lock:
                            state["done"] += 1
                            state["newly_completed"] += 1
                            done_n = state["done"]
                            new_n = state["newly_completed"]
                            elapsed = time.perf_counter() - state["t0"]
                            rate = new_n / elapsed if elapsed > 0 else 0.0
                            rem = total_records - done_n
                            eta_min = (rem / rate / 60.0) if rate > 0 else 0.0
                            diff_str = f"{ev['abs_diff']:.2e}" if ev.get("abs_diff") is not None else "n/a"
                            print(
                                f"[DONE {done_n}/{total_records}] row={current_row} id={ev.get('record_id')} "
                                f"worker={label} subs={ev.get('n_substitutions')} diff={diff_str} "
                                f"rec_t={ev.get('elapsed_sec')}s ETA={eta_min:.1f}m",
                                flush=True,
                            )
                        current_row = None
                    else:
                        # Requeue unfinished record and retire this worker (e.g. OOM on a busy GPU).
                        if current_row is not None:
                            pending.put(current_row)
                        rc = proc.wait()
                        with lock:
                            state["retired_workers"].append(
                                {"label": label, "stage": "scan", "dataset_row": current_row, "returncode": rc, "event": ev}
                            )
                        print(
                            f"[WORKER RETIRED] {label} retired on row={current_row} (rc={rc}, event={ev}); "
                            f"record requeued.",
                            flush=True,
                        )
                        current_row = None
                        return

                try:
                    proc.stdin.write(json.dumps({"cmd": "stop"}) + "\n")
                    proc.stdin.flush()
                    _read_worker_event(proc, logf)
                except Exception:
                    pass
                proc.wait()
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
                if proc.stdin is not None:
                    proc.stdin.close()
                if proc.stdout is not None:
                    proc.stdout.close()

    with ThreadPoolExecutor(max_workers=len(worker_specs)) as pool:
        futures = [pool.submit(_run_one_worker, spec) for spec in worker_specs]
        for fut in futures:
            fut.result()

    incomplete = [r for r in expected_rows if verify_shard_complete(shards_dir, r, check_hash=True) is None]
    if incomplete:
        raise RuntimeError(
            f"{len(incomplete)} records still incomplete after worker pool exited "
            f"(first 10={incomplete[:10]}). Completed shards are preserved; fix GPU state and re-run to resume."
        )
    return {
        "total_records": total_records,
        "cached_complete": already_done,
        "newly_completed": state["newly_completed"],
        "retired_workers": state["retired_workers"],
    }


def _copy_if_file(src: Path, dst: Path) -> None:
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def seal_bundle(results_dir: Path, run_meta: Optional[Dict[str, Any]] = None) -> Path:
    bundle_name = "download_bundle_scan877"
    bundle = results_dir / bundle_name
    if bundle.exists():
        shutil.rmtree(bundle)
    bundle.mkdir(parents=True, exist_ok=True)

    _copy_if_file(results_dir / "GPU_PLAN.json", bundle / "GPU_PLAN.json")
    _copy_if_file(results_dir / "inputs" / "records_manifest_877.json", bundle / "records_manifest_877.json")

    rules_dir = results_dir / "rules"
    bundle_files = (
        "BASELINE_VERIFICATION.json",
        "substitutions.jsonl.gz",
        "position_sensitivity.csv.gz",
        "record_summaries.jsonl",
        "record_summaries.jsonl.gz",
        "top10_enrichment.json",
        "discovery.jsonl.gz",
        "validation.jsonl.gz",
        "RULE_SPLIT.json",
        "RULES_LOCKED.json",
        "RULES_VALIDATION.json",
        "scan_coverage.csv",
        "summary.json",
        "sensitivity_report_877.json",
        "distance_enrichment_877.csv",
        "start_aligned_hotspots_877.csv",
        "trinucleotide_sensitivity_877.csv",
        "directed_12sub_heatmap_877.json",
        "rule_validation_table_877.csv",
    )
    for fname in bundle_files:
        _copy_if_file(rules_dir / fname, bundle / "rules" / fname)

    complete = {
        "status": "complete",
        "protocol": "independent_test_877_unified93_gpn64_v1",
        "gpn_window_offset": "pos-64",
        "run_meta": run_meta or {},
        "bundle_files": {
            str(p.relative_to(bundle)).replace("\\", "/"): _sha256(p)
            for p in sorted(bundle.rglob("*"))
            if p.is_file()
        },
    }
    complete_text = json.dumps(complete, indent=2, ensure_ascii=False) + "\n"
    (bundle / "COMPLETE.json").write_text(complete_text, encoding="utf-8")
    (results_dir / "COMPLETE.json").write_text(complete_text, encoding="utf-8")

    tar_path = results_dir / f"{bundle_name}.tar.gz"
    tar_tmp = tar_path.with_name(tar_path.name + ".partial")
    with tarfile.open(tar_tmp, "w:gz") as tf:
        tf.add(bundle, arcname=bundle_name)
    os.replace(tar_tmp, tar_path)
    print(f"[BUNDLE SEALED] {tar_path} ({tar_path.stat().st_size / (1024 * 1024):.2f} MB)", flush=True)
    return tar_path


def print_status(results_dir: Path) -> None:
    shards_dir = results_dir / "shards"
    metas = sorted(shards_dir.glob("rec_*.meta.json")) if shards_dir.is_dir() else []
    done = 0
    subs = 0
    max_diff = 0.0
    for mp in metas:
        try:
            m = json.loads(mp.read_text(encoding="utf-8"))
            if m.get("status") == "complete":
                done += 1
                subs += int(m.get("n_substitutions", 0))
                if m.get("abs_diff") is not None:
                    max_diff = max(max_diff, float(m["abs_diff"]))
        except Exception:
            continue
    print(f"[STATUS] completed_shards={done}/877, completed_substitutions={subs}, max_baseline_diff={max_diff:.2e}")
    gpu_plan = results_dir / "GPU_PLAN.json"
    if gpu_plan.is_file():
        plan = json.loads(gpu_plan.read_text(encoding="utf-8"))
        print(f"[GPU_PLAN] eligible_gpus={plan.get('eligible_gpus')}, four_gpu_feasible={plan.get('four_gpu_feasible')}")
    comp = results_dir / "COMPLETE.json"
    if comp.is_file():
        c = json.loads(comp.read_text(encoding="utf-8"))
        print(f"[COMPLETE] status={c.get('status')}, files={len(c.get('bundle_files', {}))}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "run", "analyze", "status"))
    parser.add_argument("--gpus", nargs="+", default=["auto"])
    parser.add_argument("--min-free-gb", type=float, default=DEFAULT_MIN_FREE_GB)
    parser.add_argument("--strict-gpus", action="store_true")
    parser.add_argument("--cpu-workers", type=int, default=0, help="For local CPU mock testing only")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument(
        "--retrain-results",
        type=Path,
        default=Path(os.environ.get("STARTGATE_RESULTS", str(Path(__file__).resolve().parents[1] / "outputs" / "startgate_unified93_gpn64"))),
    )
    parser.add_argument("--reference-predictions", type=Path, default=None)
    parser.add_argument("--reference-metrics", type=Path, default=None)
    parser.add_argument("--fasta", type=Path, default=Path(os.environ.get("STARTGATE_FASTA", "resources/hg38/hg38.fa")))
    parser.add_argument("--gtf", type=Path, default=Path(os.environ.get("STARTGATE_GTF", "resources/gencode50/gencode.v50.annotation.gtf.gz")))
    parser.add_argument("--msa", type=Path, default=Path(os.environ.get("STARTGATE_MSA", "resources/GPNMSA/89.zarr.zip")))
    parser.add_argument(
        "--gpn-model",
        type=Path,
        default=Path(os.environ.get("STARTGATE_GPN_MODEL", "pretrained/gpn-msa-sapiens")),
    )
    parser.add_argument("--hyena-root", type=Path, default=Path(os.environ.get("STARTGATE_HYENA_ROOT", "pretrained/hyena-dna")))
    parser.add_argument("--calm-root", type=Path, default=Path(os.environ.get("STARTGATE_CALM_ROOT", "pretrained/CaLM")))
    parser.add_argument("--calm-weights", type=Path, default=Path(os.environ.get("STARTGATE_CALM_WEIGHTS", "pretrained/CaLM/calm_verified_original.ckpt")))
    parser.add_argument("--adapter", default="src.scan_model_adapter:build_model")
    parser.add_argument("--hyena-device", default="cpu")
    parser.add_argument("--max-baseline-diff", type=float, default=1e-4)
    args = parser.parse_args()

    if args.action == "status":
        print_status(args.results)
        return

    if args.action == "check":
        check_environment(args)
        return

    args.results.mkdir(parents=True, exist_ok=True)
    ref_pred, ref_met = resolve_reference_outputs(args.reference_predictions, args.reference_metrics, args.retrain_results)
    records_jsonl, _, manifest = prepare_records(args.results, ref_pred)

    if args.action == "run":
        t0 = time.perf_counter()
        if args.adapter == "src.scan_model_adapter:build_model":
            ckpt, gpu_plan = check_environment(args)
        else:
            ckpt = args.checkpoint or (args.results / "dummy_ckpt")
            gpu_plan = {
                "mode": "cpu_workers",
                "eligible_gpus": [],
                "four_gpu_feasible": False,
            }

        if args.cpu_workers > 0:
            worker_specs = [
                {"label": f"cpu{i}", "gpu_id": None, "device": "cpu"}
                for i in range(int(args.cpu_workers))
            ]
        else:
            worker_specs = [
                {"label": f"gpu{g}", "gpu_id": int(g), "device": "cuda:0"}
                for g in gpu_plan["eligible_gpus"]
            ]

        (args.results / "GPU_PLAN.json").write_text(
            json.dumps(gpu_plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        pool_meta = run_worker_pool(
            records_jsonl=records_jsonl,
            shards_dir=args.results / "shards",
            logs_dir=args.results / "logs",
            worker_specs=worker_specs,
            checkpoint=ckpt,
            args=args,
        )
        report = run_analysis(
            records_jsonl=records_jsonl,
            shards_dir=args.results / "shards",
            output_dir=args.results / "rules",
            reference_metrics_path=ref_met,
            max_baseline_diff=args.max_baseline_diff,
        )
        seal_bundle(
            args.results,
            run_meta={
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "worker_pool": pool_meta,
                "records_manifest": manifest,
                "selected_rule_model": report["rule_validation_summary"]["selected_model"],
            },
        )
        return

    if args.action == "analyze":
        report = run_analysis(
            records_jsonl=records_jsonl,
            shards_dir=args.results / "shards",
            output_dir=args.results / "rules",
            reference_metrics_path=ref_met,
            max_baseline_diff=args.max_baseline_diff,
        )
        seal_bundle(args.results, run_meta={"mode": "analyze_only", "selected_rule_model": report["rule_validation_summary"]["selected_model"]})


if __name__ == "__main__":
    main()
