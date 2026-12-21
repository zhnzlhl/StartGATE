"""Unified fixed StartGATE adapter for single-base substitution scanning."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np


GRAPH_WINDOW_BP = 93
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


def _variant_config() -> dict[str, Any]:
    return {
        "name": "startgate",
        "annotation_mode": "conditioned13",
        "feature_mask": (True, True, True),
        "topology": "frozen",
        "use_edge_features": True,
        "shuffle_edge_attributes": False,
        "shuffle_positions": False,
        "perturbation_seed": 20230226,
    }


class UnifiedStartgateScanner:
    def __init__(self, args: Any):
        import torch

        self.torch = torch
        self.checkpoint = Path(args.checkpoint).expanduser().resolve()
        self.root = Path(__file__).resolve().parents[1]
        if str(self.root) not in sys.path:
            sys.path.insert(0, str(self.root))
        for field in ("fasta", "msa", "gpn_model", "hyena_root", "calm_root", "calm_weights"):
            value = getattr(args, field, None)
            if not value:
                raise ValueError("Missing --" + field.replace("_", "-"))
            setattr(self, field, Path(value).expanduser().resolve())
        requested_device = getattr(args, "device", "cuda:0") or "cuda:0"
        self.device = torch.device(requested_device if (requested_device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.hyena_device = str(getattr(args, "hyena_device", "cpu") or "cpu")
        self._load_graph_model()
        self._load_extractor()

    def _load_graph_model(self) -> None:
        from src.checkpoint_verifier import load_final_config
        from models import StartGATE_training as graph_training

        self.torch.backends.cuda.matmul.allow_tf32 = False
        self.torch.backends.cudnn.allow_tf32 = False
        self.graph_training = graph_training
        self.training_config = load_final_config(self.checkpoint)
        self.variant_config = _variant_config()
        self.normalization = json.loads((self.checkpoint / "normalization.json").read_text(encoding="utf-8-sig"))
        if len(self.normalization["gpn"]["mean"]) != 768 or len(self.normalization["annotation"]["mean"]) != 13:
            raise ValueError("final checkpoint normalization is not corrected13")
        self.model = graph_training.Model(GRAPH_WINDOW_BP, True, self.training_config, self.variant_config).to(self.device)
        ckpt_file = self.checkpoint / ("model.pt" if (self.checkpoint / "model.pt").is_file() else "StartGATE_final_model.pt")
        state = self.torch.load(ckpt_file, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

    def _load_extractor(self) -> None:
        from features.sequence_coevolution_prepare import UnifiedFeatureExtractor

        ext_args = SimpleNamespace(
            gpn_device=str(self.device),
            hyena_device=self.hyena_device,
            calm_device=str(self.device),
            gpn_model=self.gpn_model,
            msa=self.msa,
            fasta=self.fasta,
            hyena_root=self.hyena_root,
            hyena_name="hyenadna-small-32k-seqlen",
            calm_root=self.calm_root,
            calm_weights=self.calm_weights,
        )
        self.extractor = UnifiedFeatureExtractor.from_args(ext_args)

    @staticmethod
    def _annotation(request: dict[str, Any]) -> np.ndarray:
        annotation = request.get("annotation13") or request.get("annotation") or {}
        return np.asarray(
            [float(annotation[c]) if annotation.get(c) not in (None, "") else float("nan") for c in COLUMNS],
            dtype=np.float32,
        )

    @staticmethod
    def _clean_window(request: dict[str, Any]) -> dict[str, Any]:
        # Keep the original ClinVar variant's transcript_ref & transcript_alt untouched.
        window = copy.deepcopy(request)
        window.pop("_request_kind", None)
        window.pop("substitution", None)
        window.pop("feature_receipt", None)
        return window

    def _predict_chunk(self, requests: list[dict[str, Any]]) -> list[float]:
        if not requests:
            return []
        windows = []
        features = {name: [] for name in ("gpn128", "gpn", "hyena", "calm", "coevolution")}
        annotations = []
        for request in requests:
            substitution = request.get("substitution") if request.get("_request_kind") == "substitution" else None
            windows.append(self._clean_window(request))
            if substitution is None:
                arrays = self.extractor.extract_baseline(request)
            else:
                arrays = self.extractor.extract_with_substitution(
                    request, int(substitution["position_index"]), str(substitution["replace_with"])
                )
            for name in features:
                features[name].append(arrays[name])
            annotations.append(self._annotation(request))
        stacked = {name: np.stack(vals, axis=0) for name, vals in features.items()}
        annotation = np.stack(annotations, axis=0)
        transformed = self.graph_training.transform_annotation(annotation, self.normalization["annotation"])
        dataset = self.graph_training.Graphs(
            windows,
            stacked,
            list(range(len(windows))),
            self.normalization["gpn"],
            transformed,
            labels=False,
            variant_config=self.variant_config,
        )
        values = self.graph_training.predict(self.model, dataset, self.device, batch_size=32)
        return [float(value) for value in values]

    def scan_batch(self, requests: list[dict[str, Any]], device: Any = None) -> list[float]:
        outputs: list[float] = []
        for start in range(0, len(requests), 32):
            outputs.extend(self._predict_chunk(requests[start : start + 32]))
        if len(outputs) != len(requests):
            raise ValueError("adapter prediction coverage mismatch")
        return outputs


def build_model(args: Any) -> UnifiedStartgateScanner:
    return UnifiedStartgateScanner(args)
