"""Check the training scope and available receipts of a supplied StartGATE refit."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from pathlib import Path

from src.common import ANNOTATION_NT, PROTOCOL, SEED, read_json, require, sha
from models.experiment_config import BASE_TRAINING_CONFIG, candidate_config


def load_final_config(folder):
    folder = Path(folder)
    model_fname = "model.pt" if (folder / "model.pt").is_file() else "StartGATE_final_model.pt"
    for name in ("FIT.json", "normalization.json", model_fname):
        require((folder / name).is_file(), f"missing final checkpoint file: {name}")
    fit = read_json(folder / "FIT.json")
    require(
        fit["train_count"] == 3506 and fit["validation_count"] == 0 and fit["seed"] == SEED,
        "expected a final refit on the full development set",
    )
    config = fit["training_config"]
    require(
        all(config[section].get(key) == value for section, fields in BASE_TRAINING_CONFIG.items() for key, value in fields.items()),
        "unexpected StartGATE training configuration",
    )
    if (folder / "COMPLETE.json").is_file():
        receipt = read_json(folder / "COMPLETE.json")
        require(receipt["protocol"] == PROTOCOL, "checkpoint protocol mismatch")
        for name in ("FIT.json", "normalization.json", model_fname):
            key = "model.pt" if name == "StartGATE_final_model.pt" else name
            require(sha(folder / name) == receipt["files"][key], f"checkpoint file hash mismatch: {name}")
    identity = folder.parent.parent / "IDENTITY.json"
    if identity.is_file():
        info = read_json(identity)
        variant = candidate_config("startgate")
        variant["feature_mask"] = list(variant["feature_mask"])
        require(
            info["scope"] == "final" and info["protocol"] == PROTOCOL
            and info["graph_bp"] == 93 and info["annotation_nt"] == ANNOTATION_NT
            and info["variant_config"] == variant,
            "checkpoint identity mismatch",
        )
    return config
