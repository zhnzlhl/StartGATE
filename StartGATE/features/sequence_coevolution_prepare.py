"""Unified 93 bp feature & coevolution extractor matching 4,383-variant training exactly.

Implements:
  - GPN-MSA: 128 bp multi-tile extraction mapped by exact GRCh38 coordinates (reverse-complement checked on '-' strand), plus exact tile-cached single-base substitution.
  - HyenaDNA: direct 93 bp 5'->3' spliced/fallback mutant sequence input -> (93, 256), zeros unobserved nodes.
  - CaLM: contiguous in-frame CDS coding_tokens only (layer 12) -> (93, 768), with exact non-coding bypass & affected-run recomputation on substitutions.
  - Coevolution: reference MSA codon translation (reverse-complement on '-' strand) -> empirical 21-AA covariance + Frobenius norm = (93, 442), cached per record.

Also provides shard extraction CLI (`--rows`) and merge helpers for 4-GPU runs.
"""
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
import inspect
import itertools
import json
import os
import pickle
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np


N = 93
SHAPES = {
    "gpn": (N, 768),
    "gpn128": (128, 768),
    "hyena": (N, 256),
    "calm": (N, 768),
    "coevolution": (N, 442),
}
AA = "ACDEFGHIKLMNPQRSTVWY-"
BASES = "TCAG"
CODONS = {
    a + b + c: aa
    for (a, b, c), aa in zip(
        itertools.product(BASES, repeat=3),
        "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
    )
}
CALM_SHA = "bf536f8f19a5d3c6ebbdd53357a5e49bb0b8cc6ff7173f25ed178696e084ab11"
CALM_BYTES = 343092322
SEED = 20230226


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checked(array: Any, shape: tuple[int, ...]) -> np.ndarray:
    arr = np.asarray(array, dtype=np.float32)
    require(arr.shape == shape and bool(np.isfinite(arr).all()), f"embedding shape/nonfinite mismatch: {arr.shape} vs {shape}")
    return arr


def _vendor_dir() -> Path:
    return Path(__file__).resolve().parent / "reference_utils"


def _load_fasta_helpers():
    from features.reference_utils.fasta_reader import Fasta, reverse_complement  # type: ignore
    from features.reference_utils.hyena_encoder_checks import encode, inspect_native_tokenizer, verify_weights  # type: ignore

    return Fasta, reverse_complement, encode, inspect_native_tokenizer, verify_weights


def load_msa(msa_path: Path):
    from gpn.data import GenomeMSA  # type: ignore

    msa = GenomeMSA(str(msa_path))
    ids = {b: int(np.asarray(msa.tokenizer(np.array([b.encode()], dtype="S1"))).ravel()[0]) for b in "ACGT"}
    require(ids == dict(zip("ACGT", (1, 2, 3, 4))), "MSA tokenizer mismatch")
    return msa


def msa_codon(msa: Any, w: dict[str, Any], token: dict[str, Any], reverse_complement: Any) -> np.ndarray:
    chrom = str(w["chrom"]).replace("chr", "", 1)
    parts = [
        np.asarray(msa.get_msa(chrom, int(p) - 1, int(p), strand="+", tokenize=True))
        for p in token["genomic_positions"]
    ]
    require(all(x.ndim == 2 and x.shape[0] == 1 for x in parts), "MSA codon shape mismatch")
    raw = np.concatenate(parts, axis=0)
    bases = np.asarray(["-ACGT"[int(x)] if 0 <= int(x) <= 4 else "N" for x in raw.ravel()]).reshape(raw.shape)
    if w["strand"] == "-":
        bases = np.vectorize(lambda b: reverse_complement(b))(bases)
    require("".join(bases[:, 0]) == token["ref"], f"MSA human CDS codon disagrees with FASTA/VEP at {w.get('variant_id')}")
    ids = [
        AA.index(CODONS.get("".join(bases[:, j]), "-")) if CODONS.get("".join(bases[:, j]), "-") in AA else 20
        for j in range(raw.shape[1])
    ]
    return np.asarray(ids)


def compute_coevolution(msa: Any, w: dict[str, Any], reverse_complement: Any) -> np.ndarray:
    length = int(w["length_nt"])
    out = np.zeros((length, 442), dtype=np.float32)
    tokens = w["coding_tokens"]
    center = int(w["calm_token_indices"][w["mutation_window_index"]])
    if center < 0:
        return out
    ids = [msa_codon(msa, w, tok, reverse_complement) for tok in tokens]
    left = np.eye(21, dtype=np.float64)[ids[center]]
    for tok, ident in zip(tokens, ids):
        right = np.eye(21, dtype=np.float64)[ident]
        require(len(right) == len(left), "MSA species count changed between codons")
        cov = left.T @ right / len(left) - np.outer(left.mean(0), right.mean(0))
        vec = np.concatenate([[np.linalg.norm(cov)], cov.ravel()]).astype(np.float32)
        out[tok["window_indices"]] = vec
    require(bool(np.isfinite(out).all()), "coevolution contains nonfinite values")
    return out


class GPNRunner:
    """Coordinate-tiled GPN-MSA runner with exact per-variant tile caching."""

    def __init__(self, model: Any, msa: Any, chrom_lengths: dict[str, int], device: str, reverse_complement: Any):
        self.model = model
        self.msa = msa
        self.chrom_lengths = chrom_lengths
        self.device = device
        self.reverse_complement = reverse_complement

    @classmethod
    def from_args(cls, gpn_model: Path, msa: Any, fasta_path: Path, device: str, runtime: dict[str, Any]) -> "GPNRunner":
        import gpn.model  # type: ignore
        import torch
        from transformers import AutoConfig, AutoModel

        Fasta, reverse_complement, *_ = _load_fasta_helpers()
        config = AutoConfig.from_pretrained(str(gpn_model), local_files_only=True)
        require(config.model_type == "GPNRoFormer", "Expected GPNRoFormer checkpoint")
        model, info = AutoModel.from_pretrained(str(gpn_model), config=config, local_files_only=True, output_loading_info=True)
        require(not any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")), f"Incomplete GPN weights: {info}")
        runtime["gpn_loading"] = info
        runtime["gpn_source_sha256"] = sha256(Path(inspect.getfile(gpn.model)))
        model = model.to(device).eval()
        genome = Fasta(fasta_path)
        chrom_lengths = {chrom: info_tuple[0] for chrom, info_tuple in genome.index.items()}
        genome.handle.close()
        return cls(model, msa, chrom_lengths, device, reverse_complement)

    def _infer_block(self, tokens: np.ndarray) -> np.ndarray:
        import torch

        data = torch.tensor(tokens, dtype=torch.long, device=self.device)[None]
        with torch.no_grad():
            val = self.model(input_ids=data[:, :, 0], aux_features=data[:, :, 1:]).last_hidden_state[0].float().cpu().numpy()
        return checked(val, (128, 768))

    def prepare_baseline(self, w: dict[str, Any]) -> dict[str, Any]:
        chrom = str(w["original_chrom"]).replace("chr", "", 1)
        pos = int(w["original_pos"])
        # Official GPN-MSA window boundary: 63 bp left + variant at index 63 + 64 bp right
        base = pos - 64
        chrom_key = "chr" + chrom if ("chr" + chrom) in self.chrom_lengths else chrom
        chrom_len = self.chrom_lengths[chrom_key]
        require(0 <= base <= chrom_len - 128, "central GPN genomic context outside reference")
        coords = w["genomic_positions"]
        starts = {base}
        tile: dict[int, int] = {}
        for j, p in enumerate(coords):
            if p is not None and w["nucleotide_observed_mask"][j]:
                start = max(0, min(chrom_len - 128, base + ((int(p) - 1 - base) // 128) * 128))
                tile[j] = start
                starts.add(start)
        token_blocks: dict[int, np.ndarray] = {}
        emb_blocks: dict[int, np.ndarray] = {}
        for start in sorted(starts):
            tokens = np.asarray(self.msa.get_msa(chrom, start, start + 128, strand="+", tokenize=True)).copy()
            require(tokens.ndim == 2 and tokens.shape[0] == 128 and tokens.shape[1] >= 2, "GPN MSA shape mismatch")
            for j, s in tile.items():
                if s != start:
                    continue
                b = w["sequence_ref_masked"][j]
                b = b if w["strand"] == "+" else self.reverse_complement(b)
                require(int(tokens[int(coords[j]) - 1 - start, 0]) == "-ACGT".index(b), "GPN mapped coordinate REF mismatch")
            if start <= pos - 1 < start + 128:
                k = pos - 1 - start
                if start == base:
                    require(k == 63, f"expected variant_block_index=63 at base=pos-64, got {k}")
                require(int(tokens[k, 0]) == "-ACGT".index(w["original_ref"]), "GPN variant REF mismatch")
                tokens[k, 0] = "-ACGT".index(w["original_alt"])
            token_blocks[start] = tokens
            emb_blocks[start] = self._infer_block(tokens)
        out = np.zeros((int(w["length_nt"]), 768), dtype=np.float32)
        for j, s in tile.items():
            out[j] = emb_blocks[s][int(coords[j]) - 1 - s]
        return {
            "base": base,
            "variant_block_index": 63,
            "gpn_window_offset": "pos-64",
            "coords": coords,
            "tile": tile,
            "token_blocks": token_blocks,
            "emb_blocks": emb_blocks,
            "gpn": checked(out, (int(w["length_nt"]), 768)),
            "gpn128": emb_blocks[base],
        }

    def apply_substitution(self, w: dict[str, Any], cached: dict[str, Any], position_index: int, replace_with: str) -> dict[str, np.ndarray]:
        tile = cached["tile"]
        require(position_index in tile, f"unobserved GPN substitution position {position_index}")
        target_start = tile[position_index]
        sub_plus = replace_with if w["strand"] == "+" else self.reverse_complement(replace_with)
        tokens = cached["token_blocks"][target_start].copy()
        coord = int(cached["coords"][position_index])
        tokens[coord - 1 - target_start, 0] = "-ACGT".index(sub_plus)
        updated_block = self._infer_block(tokens)
        out = cached["gpn"].copy()
        for j, s in tile.items():
            if s == target_start:
                out[j] = updated_block[int(cached["coords"][j]) - 1 - s]
        gpn128 = updated_block if target_start == cached["base"] else cached["gpn128"]
        return {"gpn": checked(out, (int(w["length_nt"]), 768)), "gpn128": gpn128}


class HyenaRunner:
    """Direct 93 bp 5'->3' HyenaDNA runner."""

    def __init__(self, model: Any, tokenizer: Any, encode_fn: Any, device: str):
        self.model = model
        self.tokenizer = tokenizer
        self.encode_fn = encode_fn
        self.device = device

    @classmethod
    def from_args(cls, hyena_root: Path, hyena_name: str, device: str, runtime: dict[str, Any]) -> "HyenaRunner":
        import torch

        _, _, encode, inspect_native_tokenizer, verify_weights = _load_fasta_helpers()
        root_str = str(hyena_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        module = importlib.import_module("huggingface")
        native, runtime["hyena_tokenizer"] = inspect_native_tokenizer(module)
        encode(native, "ACGTN")
        model = module.HyenaDNAPreTrainedModel.from_pretrained(
            root_str, hyena_name, download=False, config=None, device="cpu", use_head=False, n_classes=2
        )
        payload = torch.load(hyena_root / hyena_name / "weights.ckpt", map_location="cpu", weights_only=False)
        runtime["hyena_weights"] = verify_weights(model, payload.get("state_dict", payload))
        del payload
        model = model.to(device).eval()
        return cls(model, native, encode, device)

    def run_sequence(self, sequence: str, observed_mask: list[bool]) -> np.ndarray:
        import torch

        ids = self.encode_fn(self.tokenizer, sequence)
        with torch.no_grad():
            val = self.model(torch.tensor([ids], dtype=torch.long, device=self.device))[0].float().cpu().numpy()
        val = checked(val, (len(sequence), 256))
        mask = np.asarray(observed_mask, dtype=bool)
        val[~mask] = 0.0
        return val


class CaLMRunner:
    """CDS-only CaLM layer-12 runner with exact non-coding bypass & run caching."""

    def __init__(self, model: Any, codon_seq_cls: Any, device: str):
        self.model = model
        self.codon_seq_cls = codon_seq_cls
        self.device = device

    @classmethod
    def from_args(cls, calm_root: Path, calm_weights: Path, device: str, runtime: dict[str, Any]) -> "CaLMRunner":
        import torch

        require(calm_weights.is_file() and calm_weights.stat().st_size == CALM_BYTES and sha256(calm_weights) == CALM_SHA,
                "CaLM checkpoint size/hash mismatch")
        root_str = str(calm_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        from calm import CaLM  # type: ignore
        from calm.sequence import CodonSequence  # type: ignore

        model = CaLM(weights_file=str(calm_weights))
        with calm_weights.open("rb") as handle:
            raw = pickle.load(handle)
        state = model.model.state_dict()
        require(set(raw) == set(state) and all(torch.equal(raw[k].cpu(), state[k].cpu()) for k in state), "CaLM incomplete weights")
        runtime["calm_verified_tensors"] = len(state)
        runtime["calm_checkpoint_sha256"] = CALM_SHA
        del raw, state
        model.model.to(device).eval()
        return cls(model, CodonSequence, device)

    def _infer_run(self, codons: list[str]) -> np.ndarray:
        import torch

        seq = "".join(codons)
        ids = self.model.tokenize(self.codon_seq_cls(seq)).to(self.device)
        decoded = [self.model.alphabet.get_tok(t) for t in ids[0].tolist()]
        require(
            decoded == ["<cls>"] + [c.replace("T", "U") for c in codons] + ["<eos>"] and not self.model.model.training,
            "CaLM native codon boundary mismatch",
        )
        with torch.no_grad():
            x = self.model.model(ids, repr_layers=[12])["representations"][12][0, 1:-1].float().cpu().numpy()
        return checked(x, (len(codons), 768))

    @staticmethod
    def _group_runs(tokens: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        runs: list[list[dict[str, Any]]] = []
        for tok in tokens:
            if not runs or int(tok["cds_codon_index"]) != int(runs[-1][-1]["cds_codon_index"]) + 1:
                runs.append([])
            runs[-1].append(tok)
        return runs

    def prepare_baseline(self, w: dict[str, Any]) -> dict[str, Any]:
        length = int(w["length_nt"])
        out = np.zeros((length, 768), dtype=np.float32)
        runs = self._group_runs(w["coding_tokens"])
        token_to_run: dict[int, tuple[int, int]] = {}
        run_cursor = 0
        for run_idx, ts in enumerate(runs):
            emb = self._infer_run([t["alt"] for t in ts])
            for pos_in_run, (t, vec) in enumerate(zip(ts, emb)):
                out[t["window_indices"]] = vec
                token_to_run[run_cursor] = (run_idx, pos_in_run)
                run_cursor += 1
        return {"runs": runs, "token_to_run": token_to_run, "calm": checked(out, (length, 768))}

    def apply_substitution(self, w: dict[str, Any], cached: dict[str, Any], position_index: int, replace_with: str) -> np.ndarray:
        token_idx = int(w["calm_token_indices"][position_index])
        if token_idx < 0:
            return cached["calm"].copy()
        run_idx, pos_in_run = cached["token_to_run"][token_idx]
        ts = cached["runs"][run_idx]
        target_tok = ts[pos_in_run]
        codon_offset = target_tok["window_indices"].index(position_index)
        codons = [t["alt"] for t in ts]
        chars = list(codons[pos_in_run])
        chars[codon_offset] = replace_with
        codons[pos_in_run] = "".join(chars)
        emb = self._infer_run(codons)
        out = cached["calm"].copy()
        for t, vec in zip(ts, emb):
            out[t["window_indices"]] = vec
        return checked(out, (int(w["length_nt"]), 768))


class UnifiedFeatureExtractor:
    """Stateful extractor with exact per-variant baseline caching for scan_substitutions."""

    def __init__(
        self,
        gpn: GPNRunner,
        hyena: HyenaRunner,
        calm: CaLMRunner,
        msa: Any,
        reverse_complement: Any,
        cache_limit: int = 8,
    ):
        self.gpn = gpn
        self.hyena = hyena
        self.calm = calm
        self.msa = msa
        self.reverse_complement = reverse_complement
        self._cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._cache_limit = int(cache_limit)

    @classmethod
    def from_args(cls, args: Any, runtime: dict[str, Any] | None = None) -> "UnifiedFeatureExtractor":
        import torch

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        rt = runtime if runtime is not None else {}
        _, reverse_complement, *_ = _load_fasta_helpers()
        msa = load_msa(args.msa)
        gpn = GPNRunner.from_args(args.gpn_model, msa, args.fasta, str(args.gpn_device), rt)
        hyena = HyenaRunner.from_args(args.hyena_root, getattr(args, "hyena_name", "hyenadna-small-32k-seqlen"), str(args.hyena_device), rt)
        calm = CaLMRunner.from_args(args.calm_root, args.calm_weights, str(args.calm_device), rt)
        return cls(gpn, hyena, calm, msa, reverse_complement)

    def _baseline(self, w: dict[str, Any]) -> dict[str, Any]:
        key = str(w.get("record_id", w.get("variant_id", w.get("dataset_row", ""))))
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached
        gpn_state = self.gpn.prepare_baseline(w)
        hyena_arr = self.hyena.run_sequence(w["sequence_alt_masked"], w["nucleotide_observed_mask"])
        calm_state = self.calm.prepare_baseline(w)
        coev_arr = compute_coevolution(self.msa, w, self.reverse_complement)
        entry = {
            "gpn_state": gpn_state,
            "calm_state": calm_state,
            "arrays": {
                "gpn": gpn_state["gpn"],
                "gpn128": gpn_state["gpn128"],
                "hyena": hyena_arr,
                "calm": calm_state["calm"],
                "coevolution": coev_arr,
            },
        }
        self._cache[key] = entry
        self._cache.move_to_end(key)
        while len(self._cache) > self._cache_limit:
            self._cache.popitem(last=False)
        return entry

    def extract_baseline(self, w: dict[str, Any]) -> dict[str, np.ndarray]:
        entry = self._baseline(w)
        return {k: v.copy() for k, v in entry["arrays"].items()}

    def extract_with_substitution(self, w: dict[str, Any], position_index: int, replace_with: str) -> dict[str, np.ndarray]:
        entry = self._baseline(w)
        gpn_res = self.gpn.apply_substitution(w, entry["gpn_state"], position_index, replace_with)
        seq = list(w["sequence_alt_masked"])
        seq[position_index] = replace_with
        hyena_arr = self.hyena.run_sequence("".join(seq), w["nucleotide_observed_mask"])
        calm_arr = self.calm.apply_substitution(w, entry["calm_state"], position_index, replace_with)
        return {
            "gpn": gpn_res["gpn"],
            "gpn128": gpn_res["gpn128"],
            "hyena": hyena_arr,
            "calm": calm_arr,
            "coevolution": entry["arrays"]["coevolution"],
        }


def read_windows(path: Path, expected_rows: int | None = 159) -> list[dict[str, Any]]:
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    if expected_rows is not None:
        require(len(rows) == expected_rows, f"expected {expected_rows} window rows, got {len(rows)}")
    else:
        require(len(rows) > 0, "empty window rows")
    return rows


def parse_selection(value: str | None, count: int) -> list[int]:
    if not value:
        return list(range(count))
    path = Path(value)
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        selected = payload.get("dataset_rows", payload) if isinstance(payload, dict) else payload
        result = sorted({int(i) for i in selected})
    elif ":" in value:
        first, last = value.split(":", 1)
        result = list(range(int(first), int(last)))
    else:
        result = sorted({int(i) for i in value.split(",") if i})
    require(bool(result) and min(result) >= 0 and max(result) < count, "row selection out of range")
    return result


def extract_shard(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    windows = read_windows(args.windows)
    selected = parse_selection(args.rows, len(windows))
    args.gpn_device = args.gpn_device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    args.hyena_device = args.hyena_device or "cpu"
    args.calm_device = args.calm_device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    runtime = {
        "protocol": "unified_symmetric_codon_93_gpn64_v1",
        "gpn_window_offset": "pos-64",
        "gpn_variant_block_index": 63,
        "selected_dataset_rows": selected,
        "windows_sha256": sha256(args.windows),
        "fasta_sha256": sha256(args.fasta),
        "python": sys.version,
        "torch": str(torch.__version__),
    }
    extractor = UnifiedFeatureExtractor.from_args(args, runtime=runtime)
    arrays = {name: np.empty((len(selected), *shape), dtype=np.float32) for name, shape in SHAPES.items()}
    for out_idx, row_idx in enumerate(selected):
        w = windows[row_idx]
        feats = extractor.extract_baseline(w)
        for name in SHAPES:
            arrays[name][out_idx] = feats[name]
        print(f"features {out_idx + 1}/{len(selected)} dataset_row={row_idx}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"rows": selected, "arrays": {}, "runtime": runtime}
    for name, value in arrays.items():
        path = args.output / f"{name}.npy"
        tmp = args.output / f"{name}.partial.npy"
        np.save(tmp, value)
        os.replace(tmp, path)
        manifest["arrays"][name] = {
            "file": path.name,
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "sha256": sha256(path),
        }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    tmp_m = args.manifest.with_name(args.manifest.name + ".partial")
    tmp_m.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_m, args.manifest)
    return manifest


def merge_shards(shard_manifests: list[Path], total_rows: int, windows_path: Path, output_dir: Path, manifest_path: Path) -> dict[str, Any]:
    """Merge GPU feature shards into ordered (total_rows, ...) arrays."""
    arrays = {name: np.empty((total_rows, *shape), dtype=np.float32) for name, shape in SHAPES.items()}
    covered: list[int] = []
    runtime_sample = None
    for m_path in shard_manifests:
        m = json.loads(m_path.read_text(encoding="utf-8"))
        if runtime_sample is None:
            runtime_sample = dict(m.get("runtime", {}))
        rows = [int(i) for i in m["rows"]]
        covered.extend(rows)
        shard_dir = m_path.parent
        if m_path.name.endswith("_manifest.json"):
            candidate_dir = m_path.parent / m_path.name[: -len("_manifest.json")]
            if candidate_dir.is_dir():
                shard_dir = candidate_dir
        for name, meta in m["arrays"].items():
            fpath = shard_dir / meta["file"]
            require(sha256(fpath) == meta["sha256"], f"shard hash mismatch: {fpath}")
            arr = np.load(fpath, allow_pickle=False)
            require(arr.shape == tuple(meta["shape"]) and bool(np.isfinite(arr).all()), f"shard invalid: {fpath}")
            arrays[name][rows] = arr
    require(sorted(covered) == list(range(total_rows)), f"merged rows incomplete: {len(covered)} vs {total_rows}")
    output_dir.mkdir(parents=True, exist_ok=True)
    merged_runtime = dict(runtime_sample or {})
    merged_runtime["protocol"] = "unified_symmetric_codon_93_gpn64_v1"
    merged_runtime["gpn_window_offset"] = "pos-64"
    merged_runtime["gpn_variant_block_index"] = 63
    merged_runtime["selected_dataset_rows"] = list(range(total_rows))
    merged_runtime["windows_sha256"] = sha256(windows_path)
    out_manifest = {"rows": list(range(total_rows)), "arrays": {}, "runtime": merged_runtime}
    for name, value in arrays.items():
        require(bool(np.isfinite(value).all()), f"nonfinite merged {name}")
        path = output_dir / f"{name}.npy"
        tmp = output_dir / f"{name}.partial.npy"
        np.save(tmp, value)
        os.replace(tmp, path)
        out_manifest["arrays"][name] = {
            "file": path.name,
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "sha256": sha256(path),
        }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_m = manifest_path.with_name(manifest_path.name + ".partial")
    tmp_m.write_text(json.dumps(out_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_m, manifest_path)
    return out_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    ext = sub.add_parser("extract")
    ext.add_argument("--windows", type=Path, required=True)
    ext.add_argument("--fasta", type=Path, required=True)
    ext.add_argument("--msa", type=Path, required=True)
    ext.add_argument("--gpn-model", type=Path, required=True)
    ext.add_argument("--hyena-root", type=Path, required=True)
    ext.add_argument("--hyena-name", default="hyenadna-small-32k-seqlen")
    ext.add_argument("--calm-root", type=Path, required=True)
    ext.add_argument("--calm-weights", type=Path, required=True)
    ext.add_argument("--gpn-device")
    ext.add_argument("--hyena-device")
    ext.add_argument("--calm-device")
    ext.add_argument("--rows")
    ext.add_argument("--output", type=Path, required=True)
    ext.add_argument("--manifest", type=Path, required=True)

    mrg = sub.add_parser("merge")
    mrg.add_argument("--manifests", type=Path, nargs="+", required=True)
    mrg.add_argument("--total-rows", type=int, default=159)
    mrg.add_argument("--windows", type=Path, required=True)
    mrg.add_argument("--output", type=Path, required=True)
    mrg.add_argument("--manifest", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "extract":
        extract_shard(args)
    else:
        merge_shards(list(args.manifests), int(args.total_rows), args.windows, args.output, args.manifest)


if __name__ == "__main__":
    main()
