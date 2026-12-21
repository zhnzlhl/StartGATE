"""Comprehensive local CPU tests for startgate_unified93_gpn64_20261215 (base = pos - 64 fix)."""
from __future__ import annotations

import ast
import gzip
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False

PKG = Path(__file__).resolve().parents[1]
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from src import common  # noqa: E402
import features.feature_cache_loader as corrected_adapter  # noqa: E402
import features.GPN_MSA_feature_prepare as extract_gpn_4383  # noqa: E402
import src.gpn_free_reuse as reuse_gpn_free  # noqa: E402
import src.scan877_orchestrator as run_scan877  # noqa: E402
import features.sequence_coevolution_prepare as unified_features  # noqa: E402
from features.reference_utils.fasta_reader import reverse_complement  # noqa: E402


class _MockMSA:
    """In-memory multi-species MSA returning fixed reference tokens by genomic coord."""

    def __init__(self, ref_seq: str, alt_species_seq: str):
        self.ref_seq = ref_seq
        self.alt_species_seq = alt_species_seq
        self.calls: list[tuple[int, int]] = []
        self.table = {"-": 0, "A": 1, "C": 2, "G": 3, "T": 4}

    def get_msa(self, chrom: str, start: int, end: int, strand: str = "+", tokenize: bool = True):
        self.calls.append((int(start), int(end)))
        col0 = np.array([self.table[b] for b in self.ref_seq[start:end]], dtype=np.int64)
        col1 = np.array([self.table[b] for b in self.alt_species_seq[start:end]], dtype=np.int64)
        return np.stack([col0, col1], axis=1)


class _MockGPNModel:
    """Deterministic context-sensitive mock model (output depends strictly on block start & window tokens)."""

    def __call__(self, input_ids, aux_features=None):
        ids_arr = input_ids.detach().cpu().numpy() if HAS_TORCH else input_ids.numpy()
        ids_np = np.asarray(ids_arr, dtype=np.float32)[0]
        weights = np.linspace(-1.0, 1.5, num=ids_np.size, dtype=np.float32)
        window_mean = float((ids_np * weights).sum())
        pos = np.arange(ids_np.size, dtype=np.float32)
        emb = np.zeros((1, ids_np.size, 768), dtype=np.float32)
        emb[0, :, 0] = ids_np + 0.01 * window_mean
        emb[0, :, 1] = pos / 128.0
        emb[0, :, 2] = window_mean
        if HAS_TORCH:
            return SimpleNamespace(last_hidden_state=torch.from_numpy(emb))
        class _ArrWrap:
            def __init__(self, a):
                self._a = a
            def __getitem__(self, item):
                return _ArrWrap(self._a[item])
            def float(self):
                return self
            def cpu(self):
                return self
            def numpy(self):
                return self._a
        return SimpleNamespace(last_hidden_state=_ArrWrap(emb))


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class TestGPN64Package(unittest.TestCase):
    def test_python38_ast_and_no_stale_references(self):
        for pyfile in common.project_python_files():
            if "__pycache__" in pyfile.parts:
                continue
            src = pyfile.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(pyfile))
            for node in ast.walk(tree):
                self.assertNotEqual(type(node).__name__, "Match", f"Python 3.10+ match in {pyfile.name}")
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("isinstance", "issubclass"):
                    for arg in node.args:
                        self.assertFalse(
                            any(isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr) for sub in ast.walk(arg)),
                            f"Runtime PEP 604 union in {pyfile.name}",
                        )
            # Check no pos - 65 bug or 20261209 clinvar reuse anywhere
            if pyfile.name not in ("test_startgate_pos64.py", "test_repo_integrity.py"):
                self.assertNotIn("pos - 65", src, f"Stale pos - 65 found in {pyfile.name}")
                self.assertNotIn("20261209", src, f"Stale 20261209 reuse path in {pyfile.name}")
        self.assertFalse((PKG / "inputs" / "reference").exists(), "Stale inputs/reference should be absent")

    def test_gpn_pos64_plus_and_minus_strand_and_multi_tile(self):
        rng = np.random.default_rng(20261215)
        ref_seq = "".join(rng.choice(list("ACGT"), size=600).tolist())
        alt_sp = "".join(rng.choice(list("ACGT"), size=600).tolist())

        # Case 1: '+' strand exon-crossing window around Pos=250
        pos = 250  # 1-based; 0-based ref index is 249 -> base=186, tile -1 = 58
        orig_ref = ref_seq[pos - 1]
        orig_alt = "A" if orig_ref != "A" else "G"
        # Build 93 coordinates where first 20 nodes lie in an upstream exon (start=80..99, inside tile 58..185)
        coords = list(range(80, 100)) + list(range(pos - 25, pos + 48))
        self.assertEqual(len(coords), 93)
        seq_ref_masked = "".join(ref_seq[c - 1] for c in coords)

        class _NumpyTensor:
            def __init__(self, arr):
                self._arr = np.asarray(arr, dtype=np.int64)
            def __getitem__(self, item):
                return _NumpyTensor(self._arr[item])
            def float(self):
                return self._arr.astype(np.float32)
            def cpu(self):
                return self
            def numpy(self):
                return self._arr

        class _DummyTorchModule:
            long = np.int64
            @staticmethod
            def tensor(data, dtype=None, device=None):
                return _NumpyTensor(data)
            @staticmethod
            def no_grad():
                from contextlib import nullcontext
                return nullcontext()

        orig_torch = sys.modules.get("torch")
        if not HAS_TORCH:
            sys.modules["torch"] = _DummyTorchModule()
        try:
            msa_plus = _MockMSA(ref_seq, alt_sp)
            runner = unified_features.GPNRunner(
                model=_MockGPNModel(),
                msa=msa_plus,
                chrom_lengths={"chr1": len(ref_seq)},
                device="cpu",
                reverse_complement=reverse_complement,
            )
            w_plus = {
                "length_nt": 93,
                "original_chrom": "chr1",
                "original_pos": pos,
                "original_ref": orig_ref,
                "original_alt": orig_alt,
                "strand": "+",
                "genomic_positions": coords,
                "nucleotide_observed_mask": [True] * 93,
                "sequence_ref_masked": seq_ref_masked,
            }
            res_plus = runner.prepare_baseline(w_plus)
            self.assertEqual(res_plus["base"], pos - 64)
            self.assertEqual(res_plus["base"], 186)
            self.assertEqual(res_plus["variant_block_index"], 63)
            self.assertEqual(res_plus["gpn_window_offset"], "pos-64")
            cent = res_plus["token_blocks"][186]
            self.assertEqual(int(cent[63, 0]), "-ACGT".index(orig_alt))
            self.assertEqual(int(cent[62, 0]), "-ACGT".index(ref_seq[pos - 2]))
            self.assertEqual(int(cent[64, 0]), "-ACGT".index(ref_seq[pos]))
            self.assertIn(58, res_plus["token_blocks"])
            self.assertEqual(res_plus["tile"][0], 58)
            self.assertIn((186, 314), msa_plus.calls)
            self.assertIn((58, 186), msa_plus.calls)

            mut_j = coords.index(pos)
            np.testing.assert_allclose(res_plus["gpn"][mut_j], res_plus["gpn128"][63], atol=1e-6)

            # Case 2: '-' strand verification
            coords_minus = list(range(pos + 45, pos - 48, -1))
            self.assertEqual(len(coords_minus), 93)
            seq_ref_minus = "".join(reverse_complement(ref_seq[c - 1]) for c in coords_minus)
            msa_minus = _MockMSA(ref_seq, alt_sp)
            runner_m = unified_features.GPNRunner(
                model=_MockGPNModel(),
                msa=msa_minus,
                chrom_lengths={"chr1": len(ref_seq)},
                device="cpu",
                reverse_complement=reverse_complement,
            )
            w_minus = {
                "length_nt": 93,
                "original_chrom": "chr1",
                "original_pos": pos,
                "original_ref": orig_ref,
                "original_alt": orig_alt,
                "strand": "-",
                "genomic_positions": coords_minus,
                "nucleotide_observed_mask": [True] * 93,
                "sequence_ref_masked": seq_ref_minus,
            }
            res_minus = runner_m.prepare_baseline(w_minus)
            self.assertEqual(res_minus["base"], 186)
            np.testing.assert_allclose(res_minus["gpn128"], res_plus["gpn128"], atol=1e-6)
        finally:
            if not HAS_TORCH:
                if orig_torch is None:
                    sys.modules.pop("torch", None)
                else:
                    sys.modules["torch"] = orig_torch

    @unittest.skipUnless(HAS_TORCH, "PyTorch is required for the model forward pass")
    def test_gpn_free_candidates_bitwise_invariant_to_gpn_values(self):
        from models.StartGATE_training import Graphs, Model
        # Verify both input_no_gpn_msa and input_no_three_features produce BITWISE IDENTICAL outputs & gradients
        with gzip.open(PKG / "inputs" / "graph" / "windows" / "windows_93.jsonl.gz", "rt", encoding="utf-8") as h:
            windows = [json.loads(h.readline()) for _ in range(16)]

        rng = np.random.default_rng(12345)
        hyena = rng.normal(size=(16, 93, 256)).astype(np.float32)
        calm = rng.normal(size=(16, 93, 768)).astype(np.float32)
        coev = rng.normal(size=(16, 93, 442)).astype(np.float32)
        ann = rng.normal(size=(16, 13)).astype(np.float32)

        arrays_a = {
            "gpn": rng.normal(size=(16, 93, 768)).astype(np.float32),
            "gpn128": rng.normal(size=(16, 128, 768)).astype(np.float32),
            "hyena": hyena,
            "calm": calm,
            "coevolution": coev,
        }
        arrays_b = {
            "gpn": rng.normal(loc=5.0, scale=3.0, size=(16, 93, 768)).astype(np.float32),
            "gpn128": rng.normal(loc=-4.0, scale=2.0, size=(16, 128, 768)).astype(np.float32),
            "hyena": hyena,
            "calm": calm,
            "coevolution": coev,
        }
        gstate_a = {"mean": np.zeros(768, np.float32).tolist(), "std": np.ones(768, np.float32).tolist()}
        gstate_b = {"mean": (np.ones(768, np.float32) * 3.0).tolist(), "std": (np.ones(768, np.float32) * 0.5).tolist()}

        from torch_geometric.loader import DataLoader

        for cand_name, vcfg in (
            ("input_no_gpn_msa", {"annotation_mode": "conditioned13", "feature_mask": (False, True, True)}),
            ("input_no_three_features", {"annotation_mode": "conditioned13", "feature_mask": (False, False, False)}),
        ):
            torch.manual_seed(20230226)
            m_a = Model(93, True, variant_config=vcfg)
            torch.manual_seed(20230226)
            m_b = Model(93, True, variant_config=vcfg)

            opt_a = torch.optim.Adam(m_a.parameters(), lr=1e-4, weight_decay=5e-4)
            opt_b = torch.optim.Adam(m_b.parameters(), lr=1e-4, weight_decay=5e-4)

            b_a = next(iter(DataLoader(Graphs(windows, arrays_a, list(range(16)), gstate_a, ann, variant_config=vcfg), batch_size=16)))
            b_b = next(iter(DataLoader(Graphs(windows, arrays_b, list(range(16)), gstate_b, ann, variant_config=vcfg), batch_size=16)))

            m_a.train()
            m_b.train()
            torch.manual_seed(777)
            la = m_a(b_a)
            torch.manual_seed(777)
            lb = m_b(b_b)
            self.assertEqual(float((la - lb).abs().max()), 0.0, f"{cand_name} forward not bitwise invariant!")

            loss_a = torch.nn.functional.cross_entropy(la, b_a.y, label_smoothing=0.1)
            loss_b = torch.nn.functional.cross_entropy(lb, b_b.y, label_smoothing=0.1)
            opt_a.zero_grad()
            opt_b.zero_grad()
            loss_a.backward()
            loss_b.backward()
            opt_a.step()
            opt_b.step()

            m_a.eval()
            m_b.eval()
            with torch.no_grad():
                pa = m_a(b_a).softmax(1)[:, 1]
                pb = m_b(b_b).softmax(1)[:, 1]
            self.assertEqual(float((pa - pb).abs().max()), 0.0, f"{cand_name} post-step prediction not invariant!")

    def test_split_cache_validation_rejects_pos65(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            base_dir = tmp / "base_feat" / "93"
            gpn_dir = tmp / "gpn_feat" / "93" / "gpn"
            base_dir.mkdir(parents=True)
            gpn_dir.mkdir(parents=True)

            # Copy expected baseline metadata & write small dummy files won't pass sha256,
            # so test extract_gpn_4383.verify_gpn_cache_complete explicitly for pos-65 vs pos-64
            wpath = common.DATA_ROOT / "inputs" / "graph" / "windows" / "windows_93.jsonl.gz"
            if not wpath.is_file():
                wpath = tmp / "dummy_windows_93.jsonl.gz"
                with gzip.open(wpath, "wt", encoding="utf-8") as gz:
                    gz.write('{"dataset_row": 0}\n')
            w_sha = common.sha(wpath)
            gpn = np.zeros((4383, 93, 768), dtype=np.float32)
            gpn128 = np.zeros((4383, 128, 768), dtype=np.float32)
            np.save(gpn_dir / "gpn.npy", gpn)
            np.save(gpn_dir / "gpn128.npy", gpn128)
            files_meta = {
                "gpn.npy": common.sha(gpn_dir / "gpn.npy"),
                "gpn128.npy": common.sha(gpn_dir / "gpn128.npy"),
            }
            # 1) Reject pos-65
            (gpn_dir / "COMPLETE.json").write_text(json.dumps({
                "protocol": common.PROTOCOL,
                "gpn_window_offset": "pos-65",
                "variant_block_index": 64,
                "rows": 4383,
                "length": 93,
                "windows_sha256": w_sha,
                "files": files_meta,
            }), encoding="utf-8")
            self.assertIsNone(extract_gpn_4383.verify_gpn_cache_complete(tmp / "gpn_feat", wpath))

            # 2) Accept valid pos-64
            (gpn_dir / "COMPLETE.json").write_text(json.dumps({
                "protocol": common.PROTOCOL,
                "gpn_window_offset": "pos-64",
                "variant_block_index": 63,
                "rows": 4383,
                "length": 93,
                "windows_sha256": w_sha,
                "files": files_meta,
            }), encoding="utf-8")
            ok = extract_gpn_4383.verify_gpn_cache_complete(tmp / "gpn_feat", wpath)
            self.assertIsNotNone(ok)
            self.assertEqual(ok["gpn_window_offset"], "pos-64")

    def test_multi_gpu_tuning_selected_items(self):
        import src.multi_gpu_trainer as multi_gpu_tuning
        all_items = multi_gpu_tuning.selected_items(None)
        self.assertEqual(len(all_items), 10)
        one = multi_gpu_tuning.selected_items(["startgate"])
        self.assertEqual([x["name"] for x in one], ["startgate"])
        with self.assertRaises(ValueError):
            multi_gpu_tuning.selected_items(["nonexistent_candidate"])

    def test_scan877_dynamic_reference_resolution(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            rdir = Path(tmpdir) / "results_new"
            ind = rdir / "final" / "startgate" / "final" / "independent_test"
            ind.mkdir(parents=True)
            (ind / "predictions.csv").write_text("dataset_row,variant_id,group,Label,probability\n", encoding="utf-8")
            (ind / "METRICS.json").write_text('{"AUROC": 0.91, "AUPR": 0.91}\n', encoding="utf-8")
            rp, rm = run_scan877.resolve_reference_outputs(None, None, rdir)
            self.assertEqual(rp, ind / "predictions.csv")
            self.assertEqual(rm, ind / "METRICS.json")

    def test_gpn_free_masking_invariant_in_source_and_config(self):
        # Verified mathematically & structurally even without local torch:
        # 1) experiment_config sets feature_mask[0] = False for exactly those two candidates
        import models.experiment_config as experiment_config
        gpn_free = [n for n in experiment_config.CANDIDATE_NAMES if not experiment_config.candidate_config(n)["feature_mask"][0]]
        self.assertEqual(gpn_free, ["input_no_gpn_msa", "input_no_three_features"])
        # 2) Model.forward zeroes x[:, :768] before backbone & passes modality_mask into backbone
        src = (PKG / "models" / "StartGATE_training.py").read_text(encoding="utf-8")
        self.assertIn("if not mask[0]: x[:, :768] = 0", src)
        bb = (PKG / "models" / "StartGATE_backbone.py").read_text(encoding="utf-8")
        self.assertIn("encoded = [encoder(chunk) if modality_mask[index]", bb)
        # 3) On server (where torch is installed), test_gpn_free_candidates_bitwise_invariant_to_gpn_values runs live!


if __name__ == "__main__":
    unittest.main(verbosity=2)
