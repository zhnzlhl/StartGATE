"""Local CPU verification tests for unified 93 bp graph + 93 bp annotation (13/13 active) package."""
from __future__ import annotations

import ast
import csv
import json
import sys
import unittest
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1]
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from features.transcript_annotation_13d import COLUMNS, UPSTREAM_NT, describe_window_93  # noqa: E402
from src.common import ANNOTATION_NT, PROTOCOL, project_python_files, read_json, sha  # noqa: E402
from features.feature_cache_loader import check_inputs  # noqa: E402
from src.data_loader import load_data  # noqa: E402
from src.scan_protocol import load_protocol  # noqa: E402
from features.reference_utils.gencode_transcripts import kozak  # noqa: E402


class Unified93Anno93Tests(unittest.TestCase):
    def test_python38_compatibility_all_files(self):
        for pyfile in project_python_files():
            if "__pycache__" in pyfile.parts:
                continue
            src = pyfile.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(pyfile))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("isinstance", "issubclass"):
                    for arg in node.args:
                        self.assertFalse(
                            any(isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr) for sub in ast.walk(arg)),
                            f"Runtime PEP 604 union in {pyfile.name}",
                        )

    def test_protocol_and_manifests(self):
        proto = load_protocol(PKG / "protocol.json")
        self.assertEqual(proto["protocol"], PROTOCOL)
        self.assertEqual(proto["graph_bp"], 93)
        self.assertEqual(proto["transcript_nt"], ANNOTATION_NT)
        self.assertEqual(proto["annotation_dim"], 13)

    def test_modeling4383_annotations_93_and_all13_active_in_every_fold(self):
        from src.common import DATA_ROOT
        if not (DATA_ROOT / 'annotations13' / 'annotations_93.csv').is_file():
            self.skipTest('Private HGMD modeling_4383 cohort not staged locally (see dataset/README.md)')
        rows, fixed, nested = load_data()
        summary = check_inputs(93, rows)
        self.assertEqual(summary["rows"], 4383)
        self.assertEqual(summary["graph_bp"], 93)
        self.assertEqual(summary["annotation_nt"], 93)

        prep = read_json(DATA_ROOT / "annotations13" / "PREPARATION.json")
        csv_path = DATA_ROOT / "annotations13" / "annotations_93.csv"
        self.assertEqual(prep["groups"]["93"]["sha256"], sha(csv_path))
        with csv_path.open("r", encoding="utf-8", newline="") as h:
            ann_rows = list(csv.DictReader(h))
        self.assertEqual(len(ann_rows), 4383)

        kozak_vals = np.array([np.nan if r["r_original_kozak"] == "" else float(r["r_original_kozak"]) for r in ann_rows])
        self.assertGreaterEqual(int(np.isfinite(kozak_vals).sum()), 3500)
        self.assertGreater(int(np.isfinite(kozak_vals[fixed["train"]]).sum()), 2500)
        for outer in nested["outer"]:
            self.assertGreater(int(np.isfinite(kozak_vals[outer["train_indices"]]).sum()), 2000)
            for inner in outer["inner"]:
                self.assertGreater(int(np.isfinite(kozak_vals[inner["train_indices"]]).sum()), 1500)

    def test_clinvar159_annotations_93(self):
        manifest = read_json(PKG / "dataset" / "clinvar159" / "annotation_manifest.json")
        csv_path = PKG / "dataset" / "clinvar159" / "annotations_93.csv"
        self.assertEqual(manifest["rows"], 159)
        self.assertEqual(manifest["width_nt"], 93)
        self.assertEqual(manifest["output_sha256"], sha(csv_path))
        self.assertEqual(manifest["missing_by_column"]["r_original_kozak"], 10)
        with csv_path.open("r", encoding="utf-8", newline="") as h:
            rows = list(csv.DictReader(h))
        self.assertEqual(len(rows), 159)
        self.assertEqual(list(rows[0].keys()), ["dataset_row", "variant_id", *COLUMNS])

    def test_kozak_quantification_at_index_45(self):
        # Strong Kozak: -3 = 'A' (index 42), +4 = 'G' (index 48)
        seq = ["C"] * 93
        seq[42] = "A"
        seq[45:48] = list("GTG")
        seq[48] = "G"
        seq[51:54] = list("ATG")
        seq[54] = "G"
        coding_mask = [True] * 48
        res = describe_window_93("".join(seq), coding_mask)
        self.assertEqual(kozak("".join(seq), UPSTREAM_NT), 2)
        self.assertEqual(res["r_original_kozak"], 2)
        self.assertEqual(res["r_candidate_fraction"], 1)
        self.assertEqual(res["candidate_distances"], [6])


if __name__ == "__main__":
    unittest.main()
