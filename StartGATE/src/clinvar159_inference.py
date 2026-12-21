"""Run frozen StartGATE ClinVar159 inference under the unified 93 bp protocol and evaluate public comparisons."""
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
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


COLUMNS = (
    "b_log_affected",
    "b_fraction",
    "b_log_unaffected_starts",
    "b_mane",
    "r_original_kozak",
    "r_candidate_fraction",
    "r_first_distance_log",
    "r_strong_candidate_fraction",
    "r_first_candidate_kozak",
    "r_early_candidate_count_log",
    "mane_window_has_atg",
    "mane_window_first_distance_log",
    "mane_window_first_distance_fraction",
)
FAMILIES = {"gpn", "gpn128", "hyena", "calm", "coevolution"}
EXPECTED_SHAPES = {
    "gpn": (93, 768),
    "gpn128": (128, 768),
    "hyena": (93, 256),
    "calm": (93, 768),
    "coevolution": (93, 442),
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_clinvar_inputs(cohort_path: Path, windows_path: Path, annotations_path: Path, feature_dir: Path, manifest_path: Path):
    with cohort_path.open("r", encoding="utf-8-sig", newline="") as handle:
        cohort = list(csv.DictReader(handle, delimiter="\t"))
    require(len(cohort) == 159, "cohort must contain 159 rows")
    with gzip.open(windows_path, "rt", encoding="utf-8") as handle:
        windows = [json.loads(line) for line in handle if line.strip()]
    require(len(windows) == len(cohort), "window count mismatch")
    with annotations_path.open("r", encoding="utf-8-sig", newline="") as handle:
        annotations = list(csv.DictReader(handle))
    require(len(annotations) == len(cohort), "annotation count mismatch")
    values = np.full((len(cohort), len(COLUMNS)), np.nan, dtype=np.float32)
    for index, (row, window, annotation) in enumerate(zip(cohort, windows, annotations)):
        require(int(row["dataset_row"]) == int(window["dataset_row"]) == int(annotation["dataset_row"]) == index, "input row order mismatch")
        require(row["variant_id"] == window["variant_id"] == annotation["variant_id"], "input variant identity mismatch")
        require(window["length_nt"] == 93 and window["group"] == "clinvar159" and window["partition"] == "temporal_test", "window protocol mismatch")
        for col_idx, col in enumerate(COLUMNS):
            val = annotation[col]
            values[index, col_idx] = np.nan if val in ("", None) else float(val)
    require(bool(np.isfinite(values[~np.isnan(values)]).all()), "nonfinite annotation value")
    feature_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    runtime = feature_manifest.get("runtime", {})
    if "windows_sha256" in runtime:
        require(sha256(windows_path) == runtime["windows_sha256"], "feature window hash mismatch")
    dataset_rows = [int(i) for i in feature_manifest["rows"]]
    require(dataset_rows == list(range(159)), "expected all 159 rows in merged feature manifest")
    arrays = {}
    for family in FAMILIES:
        entry = feature_manifest["arrays"][family]
        path = feature_dir / entry["file"]
        require(sha256(path) == entry["sha256"], f"feature hash mismatch: {family}")
        val = np.load(path, mmap_mode="r", allow_pickle=False)
        require(tuple(val.shape) == (159, *EXPECTED_SHAPES[family]) and str(val.dtype) == entry["dtype"], f"feature shape mismatch: {family}")
        require(bool(np.isfinite(val).all()), f"nonfinite feature family: {family}")
        arrays[family] = val
    return cohort, windows, values, arrays


def run_inference(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from sklearn.metrics import auc, average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score

    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from src.checkpoint_verifier import load_final_config
    from models import StartGATE_training as graph_training
    import src.public_tool_comparison as compare_final_public

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    cohort, windows, annotation, arrays = load_clinvar_inputs(
        args.cohort, args.windows, args.annotations, args.features, args.features_manifest
    )
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    config = load_final_config(args.checkpoint)
    started = time.time()
    probabilities = graph_training.load_fit(
        windows, arrays, annotation, 93, True, args.checkpoint, list(range(len(windows))), device, config
    )
    require(len(probabilities) == 159, "prediction coverage mismatch")
    probs = np.asarray(probabilities, dtype=np.float64)
    require(bool(np.isfinite(probs).all()) and bool(((0.0 <= probs) & (probs <= 1.0)).all()), "invalid probabilities")

    args.output.mkdir(parents=True, exist_ok=True)
    pred_path = args.output / "predictions.csv"
    with pred_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dataset_row", "variant_id", "Label", "probability"], lineterminator="\n")
        writer.writeheader()
        for row, prob in zip(cohort, probs):
            writer.writerow({
                "dataset_row": row["dataset_row"],
                "variant_id": row["variant_id"],
                "Label": row["Label"],
                "probability": f"{float(prob):.12g}",
            })

    y = np.array([int(r["Label"]) for r in cohort], dtype=int)
    pred = (probs >= 0.5).astype(int)
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    precision, recall, _ = precision_recall_curve(y, probs)
    order = np.argsort(recall, kind="mergesort")
    denom = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    metrics_payload = {
        "n": int(len(y)),
        "positive": int(y.sum()),
        "negative": int((y == 0).sum()),
        "AUROC": float(roc_auc_score(y, probs)),
        "average_precision": float(average_precision_score(y, probs)),
        "trapezoidal_AUPR": float(auc(recall[order], precision[order])),
        "ACC": float((pred == y).mean()),
        "Precision": float(tp / (tp + fp)) if (tp + fp) else 0.0,
        "SEN": float(tp / (tp + fn)) if (tp + fn) else 0.0,
        "SPE": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "F1": float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0,
        "MCC": float((tp * tn - fp * fn) / denom) if denom else 0.0,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "threshold": 0.5,
        "elapsed_seconds": time.time() - started,
        "protocol": "corrected13_unified93_anno93_v1",
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.output / "confusion_matrix.json").write_text(
        json.dumps({"TN": tn, "FP": fp, "FN": fn, "TP": tp, "threshold": 0.5}, indent=2) + "\n", encoding="utf-8"
    )

    compare_dir = args.output / "comparison"
    compare_final_public.compare(
        pred_path,
        args.public_scores,
        args.paired_membership,
        compare_dir,
        args.public_classification,
    )
    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--features-manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--public-scores", type=Path, required=True)
    parser.add_argument("--paired-membership", type=Path, required=True)
    parser.add_argument("--public-classification", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run_inference(args), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
