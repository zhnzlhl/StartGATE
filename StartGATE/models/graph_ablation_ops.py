"""Deterministic graph and feature transformations for ablation candidates."""

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import hashlib

import numpy as np


FEATURE_SLICES = (slice(0, 768), slice(768, 1024), slice(1024, 1792))


def _rng(sample_key, seed):
    digest = hashlib.sha256(('%d:%s' % (int(seed), str(sample_key))).encode('utf-8')).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], 'little', signed=False))


def deterministic_permutation(size, sample_key, seed):
    return _rng(sample_key, seed).permutation(size)


def shuffle_rows(values, sample_key, seed):
    values = np.asarray(values)
    return values[deterministic_permutation(len(values), sample_key, seed)].copy()


def shuffle_edge_pairs(values, sample_key, seed):
    """Shuffle star-edge attributes while preserving each reverse pair."""
    values = np.asarray(values)
    if len(values) % 2 != 0:
        raise ValueError('bidirectional edge attributes must have an even row count')
    pair_count = len(values) // 2
    permutation = deterministic_permutation(pair_count, sample_key, seed)
    first = values[:pair_count][permutation]
    second = values[pair_count:][permutation]
    return np.concatenate([first, second], axis=0).copy()


def shuffled_positions(signed_position, window_position, node_role, sample_key, seed):
    signed = np.asarray(signed_position).copy()
    window = np.asarray(window_position).copy()
    role = np.asarray(node_role).copy()
    if len(signed) <= 1:
        return signed, window, role
    noncenter = np.arange(1, len(signed), dtype=np.int64)
    source = noncenter[deterministic_permutation(len(noncenter), sample_key, seed)]
    signed[noncenter] = np.asarray(signed_position)[source]
    window[noncenter] = np.asarray(window_position)[source]
    role[noncenter] = np.asarray(node_role)[source]
    return signed, window, role


def topology(length, calm_mask, mode):
    calm = np.asarray(calm_mask, dtype=bool)
    if mode == 'star_no_edge_attr':
        pairs = [(0, node) for node in range(1, length)]
        pairs += [(node, 0) for node in range(1, length)]
    elif mode == 'chain_no_edge_attr':
        pairs = [(node, node + 1) for node in range(length - 1)]
        pairs += [(node + 1, node) for node in range(length - 1)]
    else:
        raise ValueError('unknown topology mode: ' + str(mode))
    # PyG expects edge_index in [2, num_edges] layout.
    edge_index = np.asarray(pairs, dtype=np.int64).T
    edge_valid = np.asarray([calm[src] and calm[dst] for src, dst in pairs], dtype=bool)
    edge_attr = np.zeros((len(pairs), 442), dtype=np.float32)
    return edge_index, edge_attr, edge_valid


def apply_feature_mask(values, feature_mask):
    result = np.asarray(values).copy()
    for enabled, section in zip(feature_mask, FEATURE_SLICES):
        if not enabled:
            result[:, section] = 0
    return result
