"""4-GPU orchestrator for unified 93 bp ClinVar159 inference and single-base substitution rule validation."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import argparse
import gzip
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

PKG = Path(__file__).resolve().parents[1]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check_environment(args: argparse.Namespace) -> None:
    required_paths = [
        (args.checkpoint / "model.pt" if (args.checkpoint / "model.pt").is_file() else args.checkpoint / "StartGATE_final_model.pt"),
        args.checkpoint / "normalization.json",
        args.checkpoint / "FIT.json",
        args.fasta,
        Path(str(args.fasta) + ".fai"),
        args.gtf,
        args.msa,
        args.gpn_model,
        args.hyena_root,
        args.calm_root,
        args.calm_weights,
        PKG / "dataset" / "clinvar159" / "cohort.tsv",
        PKG / "dataset" / "clinvar159" / "annotations_93.csv",
        PKG / "dataset" / "clinvar159" / "annotation_manifest.json",
        PKG / "dataset" / "clinvar159" / "full_scores.csv",
        PKG / "dataset" / "clinvar159" / "paired_membership.csv",
        PKG / "dataset" / "clinvar159" / "temporal159_classification.tsv",
    ]
    missing = [str(p) for p in required_paths if not p.exists()]
    require(not missing, "Missing required server paths:\n  " + "\n  ".join(missing))


def _worker_env(gpu: int) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES=str(gpu),
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        PYTHONHASHSEED="0",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        PYTHONPATH=str(PKG) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""),
    )
    return env


def stage1_prepare_geometry(args: argparse.Namespace) -> dict[str, Path]:
    out = args.results
    inputs_dir = out / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    windows_path = inputs_dir / "windows_93.jsonl.gz"
    window_manifest = inputs_dir / "window_manifest.json"
    records_jsonl = inputs_dir / "records_clinvar159.jsonl"

    if not (windows_path.is_file() and window_manifest.is_file()):
        subprocess.run(
            [
                sys.executable, "-B", str(PKG / "features/window_93bp_prepare.py"),
                "--cohort", str(PKG / "dataset" / "clinvar159" / "cohort.tsv"),
                "--fasta", str(args.fasta),
                "--gtf", str(args.gtf),
                "--length", "93",
                "--group", "clinvar159",
                "--partition", "temporal_test",
                "--output", str(windows_path),
                "--manifest", str(window_manifest),
            ],
            cwd=str(PKG), check=True,
        )
    if not records_jsonl.is_file():
        subprocess.run(
            [
                sys.executable, "-B", str(PKG / "src/scan_export_clinvar.py"),
                "--cohort", str(PKG / "dataset" / "clinvar159" / "cohort.tsv"),
                "--windows", str(windows_path),
                "--annotations", str(PKG / "dataset" / "clinvar159" / "annotations_93.csv"),
                "--protocol", str(PKG / "protocol.json"),
                "--output", str(records_jsonl),
            ],
            cwd=str(PKG), check=True,
        )
    wm = json.loads(window_manifest.read_text(encoding="utf-8"))
    require(wm["rows"] == 159 and wm["representations"]["start_codon_anchored"] == 135, f"Unexpected window manifest: {wm}")
    print(f"[CLINVAR STAGE 1] Prepared unified 93 bp windows & exported 159 records: {wm['representations']}", flush=True)
    return {"windows": windows_path, "window_manifest": window_manifest, "records": records_jsonl}


def _try_reuse_clinvar_features(args: argparse.Namespace, windows_path: Path) -> tuple[Path, Path] | None:
    """Only reuse ClinVar159 features from the same run directory when explicitly verified as pos-64."""
    out_dir = args.results / "clinvar159"
    cand_dir = out_dir / "features"
    cand_manifest = out_dir / "features_manifest.json"
    if not (cand_dir.is_dir() and cand_manifest.is_file()):
        return None
    try:
        manifest = json.loads(cand_manifest.read_text(encoding="utf-8"))
        rt = manifest.get("runtime", {})
        if rt.get("gpn_window_offset") != "pos-64" or int(rt.get("gpn_variant_block_index", -1)) != 63:
            return None
        win_sha = sha256(windows_path)
        if rt.get("windows_sha256") != win_sha:
            return None
        if [int(x) for x in manifest.get("rows", [])] != list(range(159)):
            return None
        for family, entry in manifest.get("arrays", {}).items():
            fpath = cand_dir / entry["file"]
            if not fpath.is_file() or sha256(fpath) != entry["sha256"]:
                return None
        print(f"[CLINVAR STAGE 2] Reusing verified pos-64 159-variant features from {cand_dir}", flush=True)
        return cand_dir, cand_manifest
    except Exception:
        return None


def stage2_extract_and_infer(args: argparse.Namespace, geom: dict[str, Path]) -> dict[str, Any]:
    out = args.results
    logs_dir = out / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = out / "clinvar159" / "inference"

    reused = _try_reuse_clinvar_features(args, geom["windows"])
    if reused is not None:
        feat_root, merged_manifest = reused
    else:
        feat_root = out / "clinvar159" / "features"
        merged_manifest = out / "clinvar159" / "features_manifest.json"
        if not (merged_manifest.is_file() and feat_root.is_dir()):
            shard_root = out / "clinvar159" / "feature_shards"
            shard_root.mkdir(parents=True, exist_ok=True)
            total_rows = 159
            num_chunks = 16
            work: queue.Queue = queue.Queue()
            shard_manifests: list[Path] = []
            for cid in range(num_chunks):
                start = total_rows * cid // num_chunks
                end = total_rows * (cid + 1) // num_chunks
                cdir = shard_root / f"chunk_{cid:02d}"
                mpath = shard_root / f"chunk_{cid:02d}_manifest.json"
                shard_manifests.append(mpath)
                work.put((cid, f"{start}:{end}", cdir, mpath))

            def worker(gpu: int) -> list[str]:
                failures = []
                env = _worker_env(gpu)
                while True:
                    try:
                        cid, row_slice, cdir, mpath = work.get_nowait()
                    except queue.Empty:
                        return failures
                    if mpath.is_file() and (cdir / "DONE.marker").is_file():
                        continue
                    print(f"[CLINVAR FEAT] chunk_{cid:02d} ({row_slice}) gpu={gpu}", flush=True)
                    cmd = [
                        sys.executable, "-B", str(PKG / "features/sequence_coevolution_prepare.py"), "extract",
                        "--windows", str(geom["windows"]), "--fasta", str(args.fasta),
                        "--msa", str(args.msa), "--gpn-model", str(args.gpn_model),
                        "--hyena-root", str(args.hyena_root), "--calm-root", str(args.calm_root),
                        "--calm-weights", str(args.calm_weights),
                        "--gpn-device", "cuda:0", "--hyena-device", "cpu", "--calm-device", "cuda:0",
                        "--rows", row_slice, "--output", str(cdir), "--manifest", str(mpath),
                    ]
                    with (logs_dir / f"feat_chunk_{cid:02d}.log").open("w", encoding="utf-8") as logf:
                        res = subprocess.run(cmd, env=env, cwd=str(PKG), stdout=logf, stderr=subprocess.STDOUT)
                    if res.returncode != 0:
                        failures.append(f"chunk_{cid:02d}")
                    else:
                        (cdir / "DONE.marker").write_text("ok\n", encoding="utf-8")

            with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
                failures = [f for sub in pool.map(worker, args.gpus) for f in sub]
            require(not failures, f"Feature extraction failed chunks: {failures}")

            subprocess.run(
                [
                    sys.executable, "-B", str(PKG / "features/sequence_coevolution_prepare.py"), "merge",
                    "--manifests", *[str(p) for p in shard_manifests],
                    "--total-rows", "159", "--windows", str(geom["windows"]),
                    "--output", str(feat_root), "--manifest", str(merged_manifest),
                ],
                cwd=str(PKG), check=True,
            )

    if not (pred_dir / "metrics.json").is_file() or not (pred_dir / "comparison" / "paired_metrics_corrected13.csv").is_file():
        subprocess.run(
            [
                sys.executable, "-B", str(PKG / "src/clinvar159_inference.py"),
                "--cohort", str(PKG / "dataset" / "clinvar159" / "cohort.tsv"),
                "--windows", str(geom["windows"]),
                "--annotations", str(PKG / "dataset" / "clinvar159" / "annotations_93.csv"),
                "--features", str(feat_root),
                "--features-manifest", str(merged_manifest),
                "--checkpoint", str(args.checkpoint),
                "--public-scores", str(PKG / "dataset" / "clinvar159" / "full_scores.csv"),
                "--paired-membership", str(PKG / "dataset" / "clinvar159" / "paired_membership.csv"),
                "--public-classification", str(PKG / "dataset" / "clinvar159" / "temporal159_classification.tsv"),
                "--device", "cuda:0",
                "--output", str(pred_dir),
            ],
            env=_worker_env(args.gpus[0]), cwd=str(PKG), check=True,
        )
    metrics_payload = json.loads((pred_dir / "metrics.json").read_text(encoding="utf-8"))
    print(
        f"[CLINVAR STAGE 2] ClinVar159 unified inference complete: AUROC={metrics_payload['AUROC']:.6f}, "
        f"AUPR={metrics_payload['trapezoidal_AUPR']:.6f}, MCC={metrics_payload['MCC']:.6f}",
        flush=True,
    )
    return {"metrics": metrics_payload, "features_manifest": merged_manifest}


def stage3_scan_and_rules(args: argparse.Namespace, geom: dict[str, Path]) -> dict[str, Any]:
    out = args.results
    rules_dir = out / "rules"
    shards_dir = rules_dir / "shards"
    logs_dir = out / "logs"
    shards_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    if (rules_dir / "summary.json").is_file() and (rules_dir / "RULES_VALIDATION.json").is_file():
        summary = json.loads((rules_dir / "summary.json").read_text(encoding="utf-8"))
        print(f"[CLINVAR STAGE 3] Already complete: total_substitutions={summary['total_substitutions']}", flush=True)
        return summary

    records = [json.loads(line) for line in geom["records"].read_text(encoding="utf-8").splitlines() if line.strip()]
    require(len(records) == 159, f"Expected 159 records, got {len(records)}")

    num_chunks = 16
    work: queue.Queue = queue.Queue()
    chunk_outputs: list[Path] = []
    for cid in range(num_chunks):
        start = len(records) * cid // num_chunks
        end = len(records) * (cid + 1) // num_chunks
        rec_path = shards_dir / f"records_{cid:02d}.jsonl"
        with rec_path.open("w", encoding="utf-8", newline="\n") as handle:
            for row in records[start:end]:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        c_out = shards_dir / f"scan_{cid:02d}"
        chunk_outputs.append(c_out)
        work.put((cid, rec_path, c_out))

    def worker(gpu: int) -> list[str]:
        failures = []
        env = _worker_env(gpu)
        while True:
            try:
                cid, rec_path, c_out = work.get_nowait()
            except queue.Empty:
                return failures
            if (c_out / "SCAN_COMPLETE.marker").is_file() and (c_out / "substitutions.jsonl").is_file():
                print(f"[SCAN SKIP] scan_{cid:02d} already complete", flush=True)
                continue
            print(f"[SCAN START] scan_{cid:02d} gpu={gpu}", flush=True)
            cmd = [
                sys.executable, "-B", str(PKG / "src/scan_substitutions.py"),
                "--records-jsonl", str(rec_path), "--output-root", str(c_out),
                "--adapter", "src.scan_model_adapter:build_model",
                "--checkpoint", str(args.checkpoint), "--fasta", str(args.fasta),
                "--msa", str(args.msa), "--gpn-model", str(args.gpn_model),
                "--hyena-root", str(args.hyena_root), "--calm-root", str(args.calm_root),
                "--calm-weights", str(args.calm_weights),
                "--protocol", str(PKG / "protocol.json"),
                "--device", "cuda:0", "--hyena-device", "cpu", "--batch-records", "1",
            ]
            with (logs_dir / f"scan_chunk_{cid:02d}.log").open("w", encoding="utf-8") as logf:
                res = subprocess.run(cmd, env=env, cwd=str(PKG), stdout=logf, stderr=subprocess.STDOUT)
            if res.returncode != 0:
                failures.append(f"scan_{cid:02d}")
                print(f"[SCAN FAIL] scan_{cid:02d} gpu={gpu} exit={res.returncode}", flush=True)
            else:
                (c_out / "SCAN_COMPLETE.marker").write_text("ok\n", encoding="utf-8")
                print(f"[SCAN DONE] scan_{cid:02d} gpu={gpu}", flush=True)

    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        failures = [f for sub in pool.map(worker, args.gpus) for f in sub]
    require(not failures, f"Scan failed chunks: {failures}")

    order = {str(r["record_id"]): idx for idx, r in enumerate(records)}
    merged_rows = []
    for c_out in chunk_outputs:
        for line in (c_out / "substitutions.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                merged_rows.append(json.loads(line))
    merged_rows.sort(key=lambda r: (order[str(r["record_id"])], int(r["position_index"]), str(r["replace_with"])))
    require(len({str(r["record_id"]) for r in merged_rows}) == 159, "Merged scan does not cover all 159 records")

    sub_jsonl = rules_dir / "substitutions.jsonl"
    sub_gz = rules_dir / "substitutions.jsonl.gz"
    with sub_jsonl.open("w", encoding="utf-8", newline="\n") as fj, gzip.open(sub_gz, "wt", encoding="utf-8", newline="\n") as fgz:
        for r in merged_rows:
            s = json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
            fj.write(s)
            fgz.write(s)

    subprocess.run(
        [sys.executable, "-B", str(PKG / "src/sensitivity_summarizer.py"), "--substitutions-jsonl", str(sub_jsonl), "--output-root", str(rules_dir)],
        cwd=str(PKG), check=True,
    )
    subprocess.run(
        [
            sys.executable, "-B", str(PKG / "src/rule_validator.py"),
            "--record-summaries", str(rules_dir / "record_summaries.jsonl"),
            "--output-dir", str(rules_dir),
            "--seed", "20230227",
            "--scope-prefix", "clinvar159",
            "--protocol-name", "clinvar159_unified93_gpn64_v1",
        ],
        cwd=str(PKG), check=True,
    )
    summary = json.loads((rules_dir / "summary.json").read_text(encoding="utf-8"))
    print(f"[CLINVAR STAGE 3] Rule scan & validation complete: total_substitutions={summary['total_substitutions']}, selected_model={summary['selected_model']}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "infer", "run"))
    parser.add_argument("--gpus", nargs="+", type=int, default=[1, 3, 0, 2])
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--gtf", type=Path, required=True)
    parser.add_argument("--msa", type=Path, required=True)
    parser.add_argument("--gpn-model", type=Path, required=True)
    parser.add_argument("--hyena-root", type=Path, required=True)
    parser.add_argument("--calm-root", type=Path, required=True)
    parser.add_argument("--calm-weights", type=Path, required=True)
    args = parser.parse_args()

    check_environment(args)
    if args.action == "check":
        print("[CHECK] ClinVar & rule validation paths ok.")
        return

    args.results.mkdir(parents=True, exist_ok=True)
    geom = stage1_prepare_geometry(args)
    inf_info = stage2_extract_and_infer(args, geom)
    rule_summary = None
    if args.action == "run":
        rule_summary = stage3_scan_and_rules(args, geom)

    complete_payload = {
        "status": "complete",
        "mode": args.action,
        "protocol": "clinvar159_unified93_gpn64_v1",
        "gpn_window_offset": "pos-64",
        "clinvar159_metrics": inf_info["metrics"],
        "rules_summary": rule_summary,
    }
    (args.results / "COMPLETE.json").write_text(json.dumps(complete_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
