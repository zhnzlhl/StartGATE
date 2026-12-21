"""Compare frozen corrected13 predictions with public method score tables."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score


TOOLS = (
    "CADD", "DANN", "CAPICE", "MetaLR", "MetaSVM", "PROVEAN",
    "GPN-MSA", "PhD-SNPg", "FATHMM", "fathmm-XF", "fathmm-MKL",
    "PoStaL", "StartPred", "StartCLR",
)


def metrics(labels: pd.Series, scores: pd.Series) -> dict[str, float]:
    y = labels.astype(int).to_numpy()
    s = scores.astype(float).to_numpy()
    precision, recall, _ = precision_recall_curve(y, s)
    order = np.argsort(recall, kind="mergesort")
    return {
        "AUROC": float(roc_auc_score(y, s)),
        "average_precision": float(average_precision_score(y, s)),
        "trapezoidal_AUPR": float(auc(recall[order], precision[order])),
    }


def classification(labels: pd.Series, scores: pd.Series) -> dict[str, float | int]:
    y = labels.astype(int).to_numpy()
    pred = (scores.astype(float).to_numpy() >= 0.5).astype(int)
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tp = int(((y == 1) & (pred == 1)).sum())
    denominator = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    return {
        "tool": "corrected13",
        "n": len(y),
        "positive": int(y.sum()),
        "negative": int((y == 0).sum()),
        "tool_accuracy": float((pred == y).mean()),
        "tool_precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "tool_sensitivity": float(tp / (tp + fn)) if tp + fn else 0.0,
        "tool_specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "tool_TP": tp,
        "tool_FP": fp,
        "tool_TN": tn,
        "tool_FN": fn,
        "tool_MCC": float((tp * tn - fp * fn) / denominator) if denominator else 0.0,
        "threshold": 0.5,
        "rule_type": "fixed_probability_threshold",
    }


def compare(corrected_path: Path, public_path: Path, paired_path: Path,
            output: Path, classification_path: Path | None = None) -> None:
    corrected = pd.read_csv(corrected_path)
    public = pd.read_csv(public_path)
    paired = pd.read_csv(paired_path)
    required = {"variant_id", "Label", "probability"}
    if not required <= set(corrected.columns):
        raise ValueError(f"corrected predictions missing columns: {sorted(required - set(corrected.columns))}")
    if paired.duplicated(["tool", "variant_id"]).any():
        raise ValueError("duplicate tool/variant_id in paired membership")
    corrected["Label"] = corrected["Label"].astype(int)
    public["Label"] = public["Label"].astype(int)
    output.mkdir(parents=True, exist_ok=True)

    full = [{
        "method": "corrected13",
        "n": len(corrected),
        "positive": int(corrected["Label"].sum()),
        "negative": int((corrected["Label"] == 0).sum()),
        **metrics(corrected["Label"], corrected["probability"]),
    }]
    pd.DataFrame(full).to_csv(output / "complete_metrics.csv", index=False)

    paired_metrics = []
    paired_rows = []
    for tool in TOOLS:
        if tool not in public.columns:
            continue
        membership = paired[paired["tool"] == tool]
        joined = membership.merge(
            corrected[["variant_id", "Label", "probability"]].rename(columns={"Label": "Label_corrected"}),
            on="variant_id",
        )
        joined = joined.merge(
            public[["variant_id", "Label", tool]].rename(columns={"Label": "Label_public"}),
            on="variant_id",
        )
        joined = joined.dropna(subset=[tool, "probability"])
        if joined.empty or joined["Label_corrected"].nunique() < 2:
            continue
        if not (joined["Label_corrected"] == joined["Label_public"]).all():
            raise ValueError(f"label mismatch for {tool}")
        corrected_metrics = metrics(joined["Label_corrected"], joined["probability"])
        public_metrics = metrics(joined["Label_corrected"], joined[tool])
        paired_metrics.append({
            "tool": tool,
            "n": len(joined),
            "positive": int(joined["Label_corrected"].sum()),
            "negative": int((joined["Label_corrected"] == 0).sum()),
            **{f"corrected13_{key}": value for key, value in corrected_metrics.items()},
            **{f"{tool}_{key}": value for key, value in public_metrics.items()},
        })
        paired_rows.extend({
            "tool": tool,
            "dataset_row": int(row["dataset_row"]),
            "variant_id": row["variant_id"],
            "Label": int(row["Label_corrected"]),
            "corrected13_probability": float(row["probability"]),
            "public_score": float(row[tool]),
        } for row in joined.to_dict("records"))
    pd.DataFrame(paired_metrics).to_csv(output / "paired_metrics_corrected13.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(output / "paired_membership_corrected13.csv", index=False)

    rows = []
    if classification_path:
        rows = pd.read_csv(classification_path, sep="\t").to_dict("records")
    rows.append(classification(corrected["Label"], corrected["probability"]))
    pd.DataFrame(rows).to_csv(output / "classification_metrics.csv", index=False)
    report = {
        "corrected_rows": len(corrected),
        "paired_tools": len(paired_metrics),
        "paired_rows": len(paired_rows),
        "protocol": "corrected13_unified93_anno93_v1",
    }
    (output / "comparison_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corrected", type=Path, required=True)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--classification", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare(args.corrected, args.public, args.paired, args.output, args.classification)


if __name__ == "__main__":
    main()
