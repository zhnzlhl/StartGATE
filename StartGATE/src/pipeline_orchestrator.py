"""Master 6-stage 4-GPU pipeline orchestrator for StartGATE unified-93 (pos-64 GPN-MSA fix)."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PKG = Path(__file__).resolve().parents[1]
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from features.GPN_MSA_feature_prepare import verify_gpn_cache_complete
from src.gpu_scheduler import DEFAULT_MIN_FREE_GB, format_gpu_report, parse_gpu_tokens, select_gpus
from src.common import DATA_ROOT, project_python_files
from src.gpn_free_reuse import DEFAULT_REUSE_FROM


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _base_env(args: argparse.Namespace, gpus: Optional[List[int]] = None, gpu_override: Optional[int] = None) -> Dict[str, str]:
    env = os.environ.copy()
    env.update(
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        CORRECTED13_BASE_FEATURE_ROOT=str(args.base_feature_root),
        CORRECTED13_FEATURE_ROOT=str(args.base_feature_root),
        CORRECTED13_GPN_FEATURE_ROOT=str(args.gpn_feature_root),
        PYTHONPATH=str(PKG) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""),
    )
    if gpu_override is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_override)
    else:
        env.pop("CUDA_VISIBLE_DEVICES", None)
    return env


def _resolve_gpus(args: argparse.Namespace) -> List[int]:
    plan = select_gpus(
        requested=parse_gpu_tokens(args.gpus),
        min_free_gb=float(args.min_free_gb),
        strict=bool(args.strict_gpus),
    )
    print(format_gpu_report(plan), flush=True)
    return [int(g) for g in plan["eligible_gpus"]]


def check_environment(args: argparse.Namespace) -> List[int]:
    required_paths = [
        args.fasta,
        Path(str(args.fasta) + ".fai"),
        args.gtf,
        args.msa,
        args.gpn_model,
        args.hyena_root,
        args.calm_root,
        args.calm_weights,
        args.base_feature_root / "93" / "hyena" / "COMPLETE.json",
        args.base_feature_root / "93" / "calm" / "COMPLETE.json",
        args.base_feature_root / "93" / "coevolution" / "COMPLETE.json",
        DATA_ROOT / "annotations13" / "annotations_93.csv",
        DATA_ROOT / "annotations13" / "PREPARATION.json",
        PKG / "dataset" / "clinvar159" / "annotations_93.csv",
        PKG / "dataset" / "clinvar159" / "annotation_manifest.json",
        DATA_ROOT / "inputs" / "graph" / "windows" / "windows_93.jsonl.gz",
    ]
    missing = [str(p) for p in required_paths if not p.exists()]
    require(not missing, "Missing required paths:\n  " + "\n  ".join(missing))

    import numpy  # noqa: F401
    import pandas  # noqa: F401
    import sklearn  # noqa: F401
    import torch  # noqa: F401
    import torch_geometric  # noqa: F401
    import gpn.model  # noqa: F401
    import transformers  # noqa: F401

    gpus = _resolve_gpus(args)
    env = _base_env(args)

    # Check inputs and unchanged hyena/calm/coevolution caches (gpn may not be extracted yet)
    gpn_ready = verify_gpn_cache_complete(args.gpn_feature_root) is not None
    chk_flag = [] if gpn_ready else ["--base-only"]
    subprocess.run([sys.executable, "-B", str(PKG / "src/environment_check.py"), *chk_flag], env=env, cwd=str(PKG), check=True)

    py_files = [
        str(p.relative_to(PKG))
        for p in project_python_files()
        if "__pycache__" not in p.parts
    ]
    subprocess.run([sys.executable, "-B", "-m", "py_compile", *py_files], env=env, cwd=str(PKG), check=True)
    subprocess.run(
        [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"],
        env=env, cwd=str(PKG), check=True,
    )
    print(f"[CHECK PASSED] gpus={gpus}, pos-64 package & unit tests ready (gpn64_cached={gpn_ready}).", flush=True)
    return gpus


def stage0_extract_gpn(args: argparse.Namespace, gpus: List[int]) -> Path:
    work_dir = args.results / "gpn_extract"
    subprocess.run(
        [
            sys.executable, "-u", "-B", str(PKG / "features/GPN_MSA_feature_prepare.py"), "run",
            "--gpus", *[str(g) for g in gpus],
            "--work-dir", str(work_dir),
            "--gpn-feature-root", str(args.gpn_feature_root),
            "--windows", str(DATA_ROOT / "inputs" / "graph" / "windows" / "windows_93.jsonl.gz"),
            "--fasta", str(args.fasta),
            "--msa", str(args.msa),
            "--gpn-model", str(args.gpn_model),
        ],
        env=_base_env(args), cwd=str(PKG), check=True,
    )
    subprocess.run([sys.executable, "-B", str(PKG / "src/environment_check.py")], env=_base_env(args), cwd=str(PKG), check=True)
    print("[STAGE 0 COMPLETE] 4,383 pos-64 GPN-MSA arrays verified.", flush=True)
    return work_dir


def stage1_development(args: argparse.Namespace, gpus: List[int]) -> Path:
    dev_dir = args.results / "development"
    status_file = dev_dir / "MULTI_GPU_STATUS.json"
    summary_file = dev_dir / "RESULTS_SUMMARY_development.json"
    if status_file.is_file() and summary_file.is_file():
        st = json.loads(status_file.read_text(encoding="utf-8"))
        if st.get("status") == "complete":
            print("[STAGE 1 SKIP] Development 10-config 5x5 nested CV already complete.", flush=True)
            return dev_dir

    env = _base_env(args)
    cmd = [
        sys.executable, "-u", "-B", str(PKG / "src/multi_gpu_trainer.py"),
        "--gpus", *[str(g) for g in gpus],
        "--scope", "development",
        "--results", str(dev_dir),
    ]
    if not args.retrain_all_10 and args.reuse_gpn_free_from is not None:
        cmd.extend(["--reuse-from", str(args.reuse_gpn_free_from)])
    subprocess.run(cmd, env=env, cwd=str(PKG), check=True)
    subprocess.run(
        [
            sys.executable, "-u", "-B", str(PKG / "src/ablation_reporter.py"),
            "--scope", "development",
            "--results", str(dev_dir),
        ],
        env=env, cwd=str(PKG), check=True,
    )
    print("[STAGE 1 COMPLETE] Development 10-config nested CV & reporting done.", flush=True)
    return dev_dir


def stage2_final_and_public877(args: argparse.Namespace, gpus: List[int]) -> Path:
    final_dir = args.results / "final"
    comp_dir = final_dir / "independent_test_comparison"
    env_main = _base_env(args, gpu_override=gpus[0])
    env_cpu = _base_env(args)
    if not ((final_dir / "startgate" / "COMPLETE.json").is_file() and (final_dir / "RESULTS_SUMMARY_final.json").is_file()):
        subprocess.run(
            [
                sys.executable, "-u", "-B", str(PKG / "src/final_refit.py"),
                "--candidate", "startgate",
                "--results", str(final_dir),
            ],
            env=env_main, cwd=str(PKG), check=True,
        )
        subprocess.run(
            [
                sys.executable, "-u", "-B", str(PKG / "src/ablation_reporter.py"),
                "--scope", "final",
                "--candidate", "startgate",
                "--results", str(final_dir),
            ],
            env=env_cpu, cwd=str(PKG), check=True,
        )
    else:
        print("[STAGE 2 SKIP] Final startgate 36-fit & 877 test already complete.", flush=True)

    ind_pred = final_dir / "startgate" / "final" / "independent_test" / "predictions.csv"
    require(ind_pred.is_file(), f"Missing 877 predictions: {ind_pred}")
    with ind_pred.open("r", encoding="utf-8") as f:
        n_rows = len(list(csv.DictReader(f)))
    require(n_rows == 877, f"Expected 877 predictions, got {n_rows}")

    if not (comp_dir / "comparison_report.json").is_file():
        pub = DATA_ROOT / "public_inputs_887"
        subprocess.run(
            [
                sys.executable, "-u", "-B", str(PKG / "src/public_tool_comparison.py"),
                "--corrected", str(ind_pred),
                "--public", str(pub / "all_887_scores.csv"),
                "--paired", str(pub / "paired_membership.csv"),
                "--classification", str(pub / "paired_summary.tsv"),
                "--output", str(comp_dir),
            ],
            env=env_cpu, cwd=str(PKG), check=True,
        )
    print("[STAGE 2 COMPLETE] Final StartGATE & 877 public comparison done.", flush=True)
    return final_dir


def stage3_holdout_and_shap(args: argparse.Namespace, gpus: List[int], dev_dir: Path, final_dir: Path) -> Tuple[Path, Path]:
    env = _base_env(args)
    holdout_dir = args.results / "holdout877"
    if not (holdout_dir / "COMPLETE.json").is_file():
        cmd = [
            sys.executable, "-u", "-B", str(PKG / "src/holdout877_ablation.py"), "run",
            "--results", str(holdout_dir),
            "--dev", str(dev_dir),
            "--baseline", str(final_dir),
            "--gpus", *[str(g) for g in gpus],
        ]
        if not args.retrain_all_10 and args.reuse_gpn_free_from is not None:
            cmd.extend(["--reuse-from", str(args.reuse_gpn_free_from)])
        subprocess.run(cmd, env=env, cwd=str(PKG), check=True)
    else:
        print("[STAGE 3A SKIP] 877 9-control holdout ablation already complete.", flush=True)

    shap_dir = args.results / "shap877"
    if not (shap_dir / "COMPLETE.json").is_file():
        subprocess.run(
            [
                sys.executable, "-u", "-B", str(PKG / "src/shap877_attribution.py"), "run",
                "--results", str(shap_dir),
                "--baseline", str(final_dir),
                "--gpus", *[str(g) for g in gpus],
            ],
            env=env, cwd=str(PKG), check=True,
        )
    else:
        print("[STAGE 3B SKIP] 877 13-active-annotation SHAP already complete.", flush=True)
    return holdout_dir, shap_dir


def stage4_clinvar_and_rules(args: argparse.Namespace, gpus: List[int], final_dir: Path) -> Path:
    clinvar_dir = args.results / "clinvar_rules"
    ckpt = final_dir / "startgate" / "final" / "refit"
    if (clinvar_dir / "COMPLETE.json").is_file():
        c = json.loads((clinvar_dir / "COMPLETE.json").read_text(encoding="utf-8"))
        if c.get("mode") == "run" and c.get("gpn_window_offset") == "pos-64":
            print("[STAGE 4 SKIP] ClinVar159 (pos-64) inference & 41,871-sub rules already complete.", flush=True)
            return clinvar_dir

    subprocess.run(
        [
            sys.executable, "-u", "-B", str(PKG / "src/clinvar159_rules_runner.py"), "run",
            "--gpus", *[str(g) for g in gpus],
            "--results", str(clinvar_dir),
            "--checkpoint", str(ckpt),
            "--fasta", str(args.fasta),
            "--gtf", str(args.gtf),
            "--msa", str(args.msa),
            "--gpn-model", str(args.gpn_model),
            "--hyena-root", str(args.hyena_root),
            "--calm-root", str(args.calm_root),
            "--calm-weights", str(args.calm_weights),
        ],
        env=_base_env(args), cwd=str(PKG), check=True,
    )
    print("[STAGE 4 COMPLETE] ClinVar159 fresh extraction, comparison & 41,871-sub rules done.", flush=True)
    return clinvar_dir


def stage5_scan877(args: argparse.Namespace, gpus: List[int], final_dir: Path) -> Path:
    scan_dir = args.results / "scan877"
    if (scan_dir / "COMPLETE.json").is_file():
        c = json.loads((scan_dir / "COMPLETE.json").read_text(encoding="utf-8"))
        if c.get("status") == "complete" and c.get("gpn_window_offset") == "pos-64":
            print("[STAGE 5 SKIP] 877 independent test 228,801-sub scan already complete.", flush=True)
            return scan_dir

    ckpt = final_dir / "startgate" / "final" / "refit"
    ref_pred = final_dir / "startgate" / "final" / "independent_test" / "predictions.csv"
    ref_met = final_dir / "startgate" / "final" / "independent_test" / "METRICS.json"
    subprocess.run(
        [
            sys.executable, "-u", "-B", str(PKG / "src/scan877_orchestrator.py"), "run",
            "--gpus", *[str(g) for g in gpus],
            "--min-free-gb", str(args.min_free_gb),
            "--results", str(scan_dir),
            "--checkpoint", str(ckpt),
            "--retrain-results", str(args.results),
            "--reference-predictions", str(ref_pred),
            "--reference-metrics", str(ref_met),
            "--fasta", str(args.fasta),
            "--gtf", str(args.gtf),
            "--msa", str(args.msa),
            "--gpn-model", str(args.gpn_model),
            "--hyena-root", str(args.hyena_root),
            "--calm-root", str(args.calm_root),
            "--calm-weights", str(args.calm_weights),
            "--hyena-device", "cpu",
        ],
        env=_base_env(args), cwd=str(PKG), check=True,
    )
    print("[STAGE 5 COMPLETE] 877 independent test 228,801-sub scan & 526-group rules done.", flush=True)
    return scan_dir


def _copy_if_file(src: Path, dst: Path) -> None:
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _copy_tree_files(src_dir: Path, dst_dir: Path) -> None:
    if not src_dir.is_dir():
        return
    for p in sorted(src_dir.rglob("*")):
        if p.is_file():
            rel = p.relative_to(src_dir)
            out = dst_dir / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, out)


def seal_bundle(
    args: argparse.Namespace,
    gpn_work_dir: Path,
    dev_dir: Path,
    final_dir: Path,
    holdout_dir: Path,
    shap_dir: Path,
    clinvar_dir: Path,
    scan_dir: Path,
) -> Path:
    bundle_name = "download_bundle_gpn64_all"
    bundle = args.results / bundle_name
    if bundle.exists():
        shutil.rmtree(bundle)
    bundle.mkdir(parents=True, exist_ok=True)

    # 0. Stage 0 manifest
    _copy_if_file(gpn_work_dir / "GPN64_COMPLETE.json", bundle / "gpn_extract" / "GPN64_COMPLETE.json")

    # 1. Development summaries & OOF
    for fname in ("candidate_results_development.csv", "RESULTS_SUMMARY_development.json", "MULTI_GPU_STATUS.json", "MULTI_GPU_SUMMARY.json"):
        _copy_if_file(dev_dir / fname, bundle / "development" / fname)
    for cand_dir in sorted(dev_dir.iterdir()):
        if cand_dir.is_dir() and (cand_dir / "SUMMARY.json").is_file():
            cname = cand_dir.name
            for fn in ("SUMMARY.json", "metrics_summary.csv", "outer_folds.csv", "REUSED_GPN_INVARIANT.json"):
                _copy_if_file(cand_dir / fn, bundle / "development" / cname / fn)
            _copy_if_file(cand_dir / "OOF" / "predictions.csv", bundle / "development" / cname / "OOF_predictions.csv")

    # 2. Final StartGATE, 877 test & public comparison
    _copy_if_file(final_dir / "RESULTS_SUMMARY_final.json", bundle / "final" / "RESULTS_SUMMARY_final.json")
    _copy_if_file(final_dir / "candidate_results_final.csv", bundle / "final" / "candidate_results_final.csv")
    sg_final = final_dir / "startgate"
    for fname in ("SUMMARY.json", "metrics_summary.csv", "outer_folds.csv", "IDENTITY.json", "COMPLETE.json"):
        _copy_if_file(sg_final / fname, bundle / "final" / "startgate" / fname)
    for fname in ("FIT.json", "normalization.json", "model.pt", "history.csv", "COMPLETE.json"):
        _copy_if_file(sg_final / "final" / "refit" / fname, bundle / "final" / "startgate" / "refit" / fname)
    for fname in ("METRICS.json", "predictions.csv", "COMPLETE.json"):
        _copy_if_file(sg_final / "final" / "independent_test" / fname, bundle / "final" / "startgate" / "independent_test" / fname)
    _copy_tree_files(final_dir / "independent_test_comparison", bundle / "final" / "independent_test_comparison")

    # 3. 877 holdout ablation tables & reused markers
    _copy_tree_files(holdout_dir / "tables", bundle / "holdout877" / "tables")
    _copy_if_file(holdout_dir / "COMPLETE.json", bundle / "holdout877" / "COMPLETE.json")
    for cand_dir in sorted(holdout_dir.iterdir()):
        if cand_dir.is_dir() and (cand_dir / "REUSED_GPN_INVARIANT.json").is_file():
            _copy_if_file(cand_dir / "REUSED_GPN_INVARIANT.json", bundle / "holdout877" / cand_dir.name / "REUSED_GPN_INVARIANT.json")

    # 4. 877 SHAP
    for fname in ("BACKGROUND.json", "SUMMARY.json", "COMPLETE.json"):
        _copy_if_file(shap_dir / fname, bundle / "shap877" / fname)
    _copy_tree_files(shap_dir / "tables", bundle / "shap877" / "tables")

    # 5. ClinVar159 inference, comparison, 41,871 scan & 80/79 rules
    for fname in ("windows_93.jsonl.gz", "window_manifest.json", "records_clinvar159.jsonl"):
        _copy_if_file(clinvar_dir / "inputs" / fname, bundle / "clinvar159" / fname)
    for fname in ("metrics.json", "confusion_matrix.json", "predictions.csv"):
        _copy_if_file(clinvar_dir / "clinvar159" / "inference" / fname, bundle / "clinvar159" / fname)
    _copy_tree_files(clinvar_dir / "clinvar159" / "inference" / "comparison", bundle / "clinvar159" / "comparison")
    _copy_if_file(clinvar_dir / "clinvar159" / "features_manifest.json", bundle / "clinvar159" / "features_manifest.json")
    for fname in (
        "substitutions.jsonl.gz", "position_sensitivity.csv.gz", "record_summaries.jsonl",
        "discovery.jsonl.gz", "validation.jsonl.gz", "RULE_SPLIT.json",
        "RULES_LOCKED.json", "RULES_VALIDATION.json", "scan_coverage.csv",
        "top10_enrichment.json", "summary.json",
    ):
        _copy_if_file(clinvar_dir / "rules" / fname, bundle / "clinvar_rules" / fname)

    # 6. 877 independent test 228,801 scan & 526-group rules
    _copy_tree_files(scan_dir / "download_bundle_scan877", bundle / "scan877")

    complete = {
        "status": "complete",
        "protocol": "full4383_disjoint_unified93_gpn64_v1",
        "gpn_window_offset": "pos-64",
        "gpn_variant_block_index": 63,
        "bundle_files": {
            str(p.relative_to(bundle)).replace("\\", "/"): sha256(p)
            for p in sorted(bundle.rglob("*")) if p.is_file()
        },
    }
    complete_text = json.dumps(complete, indent=2, ensure_ascii=False) + "\n"
    (bundle / "COMPLETE.json").write_text(complete_text, encoding="utf-8")
    (args.results / "COMPLETE.json").write_text(complete_text, encoding="utf-8")

    tar_path = args.results / f"{bundle_name}.tar.gz"
    tar_tmp = tar_path.with_name(tar_path.name + ".partial")
    with tarfile.open(tar_tmp, "w:gz") as tf:
        tf.add(bundle, arcname=bundle_name)
    os.replace(tar_tmp, tar_path)
    print(f"[BUNDLE SEALED] {tar_path} ({tar_path.stat().st_size / (1024 * 1024):.2f} MB)", flush=True)
    return tar_path


def print_status(args: argparse.Namespace) -> None:
    r = args.results
    # Stage 0
    s0_shards = len(list((r / "gpn_extract" / "shards").glob("shard_*/DONE.marker"))) if (r / "gpn_extract" / "shards").is_dir() else 0
    s0_done = verify_gpn_cache_complete(args.gpn_feature_root) is not None
    # Stage 1
    s1_done = sum(1 for d in (r / "development").iterdir() if d.is_dir() and (d / "COMPLETE.json").is_file()) if (r / "development").is_dir() else 0
    # Stage 2
    s2_met = r / "final" / "startgate" / "final" / "independent_test" / "METRICS.json"
    s2_str = "pending"
    if s2_met.is_file():
        m = json.loads(s2_met.read_text(encoding="utf-8"))
        s2_str = f"AUROC={m['AUROC']:.4f}, AUPR={m['AUPR']:.4f}"
    # Stage 3A & 3B
    s3a_done = sum(1 for d in (r / "holdout877").iterdir() if d.is_dir() and (d / "HOLDOUT_COMPLETE.json").is_file()) if (r / "holdout877").is_dir() else 0
    s3b_done = (r / "shap877" / "COMPLETE.json").is_file()
    # Stage 4
    s4_done = (r / "clinvar_rules" / "COMPLETE.json").is_file()
    s4_chunks = len(list((r / "clinvar_rules" / "rules" / "shards").glob("scan_*/SCAN_COMPLETE.marker"))) if (r / "clinvar_rules" / "rules" / "shards").is_dir() else 0
    # Stage 5
    s5_shards = len(list((r / "scan877" / "shards").glob("rec_*.meta.json"))) if (r / "scan877" / "shards").is_dir() else 0
    s5_done = (r / "scan877" / "COMPLETE.json").is_file()
    # Bundle
    all_done = (r / "COMPLETE.json").is_file()
    print(
        f"[STATUS gpn64]\n"
        f"  Stage 0 (gpn_extract 4383): shards={s0_shards}/32, cache_complete={s0_done}\n"
        f"  Stage 1 (development 5x5):  candidates={s1_done}/10\n"
        f"  Stage 2 (final startgate):  {s2_str}\n"
        f"  Stage 3A (holdout877):      controls={s3a_done}/9, complete={(r / 'holdout877' / 'COMPLETE.json').is_file()}\n"
        f"  Stage 3B (shap877):         complete={s3b_done}\n"
        f"  Stage 4 (clinvar159):       scan_chunks={s4_chunks}/16, complete={s4_done}\n"
        f"  Stage 5 (scan877):          shards={s5_shards}/877, complete={s5_done}\n"
        f"  ALL COMPLETE:               {all_done}  bundle={(r / 'download_bundle_gpn64_all.tar.gz').is_file()}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "run", "status"))
    parser.add_argument("--gpus", nargs="+", default=["1", "3", "0", "2"])
    parser.add_argument("--min-free-gb", type=float, default=DEFAULT_MIN_FREE_GB)
    parser.add_argument("--strict-gpus", action="store_true")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--gpn-feature-root", type=Path, required=True)
    parser.add_argument("--base-feature-root", type=Path, required=True)
    parser.add_argument("--reuse-gpn-free-from", type=Path, default=DEFAULT_REUSE_FROM)
    parser.add_argument("--retrain-all-10", action="store_true")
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
    args = parser.parse_args()

    if args.action == "status":
        print_status(args)
        return

    t0 = time.perf_counter()
    gpus = check_environment(args)
    if args.action == "check":
        return

    args.results.mkdir(parents=True, exist_ok=True)
    gpn_work = stage0_extract_gpn(args, gpus)
    dev_dir = stage1_development(args, gpus)
    final_dir = stage2_final_and_public877(args, gpus)
    holdout_dir, shap_dir = stage3_holdout_and_shap(args, gpus, dev_dir, final_dir)
    clinvar_dir = stage4_clinvar_and_rules(args, gpus, final_dir)
    scan_dir = stage5_scan877(args, gpus, final_dir)
    seal_bundle(args, gpn_work, dev_dir, final_dir, holdout_dir, shap_dir, clinvar_dir, scan_dir)
    print(f"[ALL GPN64 STAGES COMPLETE] elapsed={time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
