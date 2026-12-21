"""Standalone HyenaDNA tokenizer and checkpoint verification helpers (Python 3.8+)."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import hashlib
import importlib
import inspect
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def resource_info(path: str | Path, full_hash: bool = False) -> dict[str, Any]:
    p = Path(path)
    return {"path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p) if full_hash else None}


def construct_native_tokenizer(tokenizer_class):
    kwargs = dict(characters=["A", "C", "G", "T", "N"], model_max_length=32770)
    try:
        return tokenizer_class(**kwargs), False
    except NotImplementedError:
        class VocabularyCompatibleTokenizer(tokenizer_class):
            def __init__(self, *args, **kwargs):
                characters = kwargs["characters"]
                bootstrap = {
                    "[CLS]": 0,
                    "[SEP]": 1,
                    "[BOS]": 2,
                    "[MASK]": 3,
                    "[PAD]": 4,
                    "[RESERVED]": 5,
                    "[UNK]": 6,
                    **{ch: i + 7 for i, ch in enumerate(characters)},
                }
                self._vocab_str_to_int = bootstrap.copy()
                self._vocab_int_to_str = {v: k for k, v in bootstrap.items()}
                super().__init__(*args, **kwargs)
                if self._vocab_str_to_int != bootstrap:
                    raise ValueError("Native final vocabulary differs from verified initialization vocabulary")

            def get_vocab(self):
                vocab = {self._convert_id_to_token(i): i for i in range(self.vocab_size)}
                if len(vocab) != self.vocab_size or any(not isinstance(t, str) for t in vocab):
                    raise ValueError("Native vocabulary cannot be reconstructed bijectively")
                for token, token_id in vocab.items():
                    if self._convert_token_to_id(token) != token_id:
                        raise ValueError("Native vocabulary ID roundtrip failed")
                vocab.update(getattr(self, "_added_tokens_encoder", {}))
                return vocab

        return VocabularyCompatibleTokenizer(**kwargs), True


def inspect_native_tokenizer(module):
    tokenizer_class = getattr(module, "CharacterTokenizer", None)
    if tokenizer_class is None:
        tokenizer_class = importlib.import_module("src.dataloaders.datasets.hg38_char_tokenizer").CharacterTokenizer
    source = resource_info(inspect.getfile(tokenizer_class), True)
    native, adapted = construct_native_tokenizer(tokenizer_class)
    mapping = {b: native.encode(b, add_special_tokens=False) for b in "ACGTN"}
    for b, ids in mapping.items():
        if len(ids) != 1 or native._convert_token_to_id(b) != ids[0]:
            raise ValueError("Native encode/token-ID disagreement for " + b)
    probe = "ACGTNACGT"
    if native.encode(probe, add_special_tokens=False) != [mapping[b][0] for b in probe]:
        raise ValueError("Native sequence encoding is not consistent with per-base encoding")
    report = {
        "status": "inspected",
        "source": source,
        "mapping": mapping,
        "get_vocab_compatibility_adapter": adapted,
        "extractor_mapping": {b: i for i, b in enumerate("ACGTN")},
        "matches_extractor": all(mapping[b] == [i] for i, b in enumerate("ACGTN")),
    }
    return native, report


def encode(tokenizer, sequence: str) -> list[int]:
    if set(sequence) - set("ACGTN"):
        raise ValueError("Unsupported DNA character")
    ids = tokenizer.encode(sequence, add_special_tokens=False)
    if ids != ["ACGTN".index(b) + 7 for b in sequence]:
        raise ValueError("Native tokenizer differs from verified ACGTN=7..11")
    return ids


def verify_weights(model, raw: dict) -> dict[str, Any]:
    """Compare EVERY model state tensor against raw checkpoint, not loader defaults."""
    import torch

    matched = {}
    for key, value in model.state_dict().items():
        candidates = []
        for source, tensor in raw.items():
            normalized = source[6:] if source.startswith("model.") else source
            normalized = normalized.replace(".mixer.layer.", ".mixer.")
            normalized = normalized.replace(".mlp.layer.", ".mlp.")
            if normalized == key:
                candidates.append((source, tensor))
        if len(candidates) != 1:
            raise ValueError("Checkpoint identity missing/ambiguous: " + key)
        source, tensor = candidates[0]
        if tensor.shape != value.shape or not torch.equal(tensor.cpu().to(value.dtype), value.detach().cpu()):
            raise ValueError("Loaded weight differs from raw checkpoint: " + key)
        matched[key] = source
    if not matched:
        raise ValueError("Empty model state")
    return {
        "verified_tensors": len(matched),
        "mapping": matched,
        "unused_checkpoint_keys": sorted(set(raw) - set(matched.values())),
    }
