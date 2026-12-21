"""Unified 93 bp annotations (annotations_93.csv) and split feature cache loader (pos-64 GPN + frozen Hyena/CaLM/Coevolution)."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import gzip
import json
import os
from pathlib import Path

import numpy as np

from src.common import ANNOTATION_NT, HERE, LENGTHS, PROTOCOL, REPO_ROOT, read_json, require, sha, table, timed, write_json


ROW_COUNT = 4383
COLUMNS = (
    'b_log_affected', 'b_fraction', 'b_log_unaffected_starts', 'b_mane',
    'r_original_kozak', 'r_candidate_fraction', 'r_first_distance_log',
    'r_strong_candidate_fraction', 'r_first_candidate_kozak', 'r_early_candidate_count_log',
    'mane_window_has_atg', 'mane_window_first_distance_log', 'mane_window_first_distance_fraction',
)
WIDTHS = {'gpn': 768, 'hyena': 256, 'calm': 768, 'coevolution': 442}
BASE_FAMILIES = ('hyena', 'calm', 'coevolution')
WINDOW_PROTOCOL = 'full4383_disjoint_symmetric_codon_v1'
OLD_BASE_PROTOCOL = 'full4383_disjoint_symmetric15_v1'
GRAPH_FIELDS = (
    'variant_id', 'graph_node_window_indices', 'graph_node_observed_mask',
    'graph_node_calm_token_indices', 'edge_index', 'edge_flank_nodes',
    'graph_signed_positions', 'transcript_ref', 'transcript_alt', 'Label',
)


def window_path(length):
    require(length in LENGTHS, 'unsupported graph length')
    return HERE / 'inputs' / 'graph' / 'windows' / ('windows_%d.jsonl.gz' % length)


def load_inputs(length, rows, keep_windows):
    path = window_path(length)
    require(len(rows) == ROW_COUNT, 'expected 4383 global rows')
    graph = read_json(HERE / 'inputs/graph/PREPARATION.json')
    window_hash = sha(path)
    require(
        graph['protocol'] == WINDOW_PROTOCOL and graph['groups'][str(length)] == {'sha256': window_hash, 'rows': ROW_COUNT},
        'frozen window manifest mismatch',
    )
    width = ANNOTATION_NT
    receipt = read_json(HERE / 'annotations13/PREPARATION.json')
    group = receipt['groups'][str(length)]
    annotation_path = HERE / 'annotations13' / ('annotations_%d.csv' % width)
    require(receipt['columns'] == list(COLUMNS), 'expected the 13 frozen annotation columns in order')
    require(group['width_nt'] == width and group['sha256'] == sha(annotation_path), 'unified 93 bp annotation mismatch')
    samples = table(annotation_path, ',')
    require(
        len(samples) == ROW_COUNT and list(samples[0]) == ['dataset_row', 'variant_id', *COLUMNS],
        'annotation row count or header changed',
    )

    windows = []
    values = np.empty((ROW_COUNT, len(COLUMNS)), dtype=np.float32)
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        for index, (row, sample) in enumerate(zip(rows, samples)):
            line = handle.readline()
            require(bool(line), 'incomplete window records')
            window = json.loads(line)
            expected = (
                index, row['variant_id'], str(row['group']), row['partition'], int(row['Label']),
                str(row['Chrom']), int(row['Pos']), row['Ref'], row['Alt'],
            )
            observed = (
                window['dataset_row'], window['variant_id'], str(window['group']), window['partition'],
                window['Label'], str(window['original_chrom']), window['original_pos'],
                window['original_ref'], window['original_alt'],
            )
            require(
                observed == expected and window['protocol'] == WINDOW_PROTOCOL and window['length_nt'] == length,
                'window identity mismatch at row %d' % index,
            )
            require(
                int(sample['dataset_row']) == int(row['dataset_row']) == index and sample['variant_id'] == row['variant_id'],
                'annotation identity mismatch at row %d' % index,
            )
            require(None not in sample and None not in sample.values(), 'malformed annotation row %d' % index)
            values[index] = [float(sample[column]) if sample[column] else np.nan for column in COLUMNS]
            if keep_windows:
                windows.append({field: window[field] for field in GRAPH_FIELDS})
        require(not handle.readline(), 'unexpected extra window record')
    require(not np.isinf(values).any(), 'infinite annotation')
    missing = dict(zip(COLUMNS, np.isnan(values).sum(axis=0).tolist()))
    require(missing == group['missing_by_column'], 'annotation missingness changed')
    summary = dict(
        rows=ROW_COUNT, graph_bp=length, annotation_nt=width, columns=list(COLUMNS),
        window_sha256=window_hash, annotation_sha256=group['sha256'],
    )
    return summary, windows, values


def check_inputs(length, rows):
    summary, _, _ = load_inputs(length, rows, keep_windows=False)
    return summary


def _resolve_base_feature_root():
    env_val = os.environ.get('CORRECTED13_BASE_FEATURE_ROOT') or os.environ.get('CORRECTED13_FEATURE_ROOT')
    if env_val:
        return Path(env_val)
    return REPO_ROOT / 'features_cache' / 'base_frozen'


def _resolve_gpn_feature_root():
    env_val = os.environ.get('CORRECTED13_GPN_FEATURE_ROOT')
    if env_val:
        return Path(env_val)
    return REPO_ROOT / 'features_cache' / 'gpn_pos64'


def check_cache(length, require_gpn=True):
    window_hash = sha(window_path(length))
    manifest_dir = REPO_ROOT / 'features'
    receipts = read_json(manifest_dir / 'feature_manifest_93bp.json')
    require(set(receipts) == set(WIDTHS), 'wrong baseline cache manifest')

    base_source = _resolve_base_feature_root()
    base_cache = base_source / str(length)
    arrays = {}
    runtime = receipts['hyena']['signature']['runtime']

    for family in BASE_FAMILIES:
        channels = WIDTHS[family]
        folder = base_cache / family
        expected = receipts[family]
        pkg_sha = receipts[family]['signature']['package']
        signature = dict(package=pkg_sha, length=length, windows=window_hash, runtime=runtime, family=family)
        require(
            expected['protocol'] == OLD_BASE_PROTOCOL and expected['signature'] == signature,
            'base cache signature differs from frozen source: ' + str(folder),
        )
        require(
            read_json(folder / 'COMPLETE.json') == expected,
            'base cache completion manifest mismatch: ' + str(folder / 'COMPLETE.json'),
        )
        shapes = {family: (ROW_COUNT, length, channels)}
        names = {name + '.npy' for name in shapes}
        require(set(expected['files']) == names, 'baseline file list mismatch: ' + str(folder))
        actual = {path.name for path in folder.glob('*.npy')}
        require(
            actual == names,
            'cache array members changed at %s: missing=%s, extra=%s' % (folder, sorted(names - actual), sorted(actual - names)),
        )
        for name, shape in shapes.items():
            path = folder / (name + '.npy')
            require(path.is_file() and sha(path) == expected['files'][path.name], 'cache file SHA-256 mismatch: ' + str(path))
            array = np.load(path, allow_pickle=False, mmap_mode='r')
            require(
                array.dtype == np.float32 and array.shape == shape and not array.flags.writeable,
                'cache shape/dtype/access mismatch: ' + str(path),
            )
            arrays[name] = array

    if require_gpn:
        gpn_source = _resolve_gpn_feature_root()
        gpn_folder = gpn_source / str(length) / 'gpn'
        gpn_marker = gpn_folder / 'COMPLETE.json'
        require(gpn_marker.is_file(), 'missing pos-64 GPN-MSA cache marker: ' + str(gpn_marker))
        gpn_meta = read_json(gpn_marker)
        require(gpn_meta.get('protocol') == PROTOCOL, 'GPN cache protocol mismatch: ' + str(gpn_meta.get('protocol')))
        require(gpn_meta.get('gpn_window_offset') == 'pos-64', 'GPN cache must use pos-64 offset')
        require(int(gpn_meta.get('variant_block_index', -1)) == 63, 'GPN cache variant_block_index must be 63')
        require(int(gpn_meta.get('rows', -1)) == ROW_COUNT and int(gpn_meta.get('length', -1)) == length, 'GPN cache dims mismatch')
        require(gpn_meta.get('windows_sha256') == window_hash, 'GPN cache windows_sha256 mismatch')
        gpn_shapes = {'gpn': (ROW_COUNT, length, 768), 'gpn128': (ROW_COUNT, 128, 768)}
        require(set(gpn_meta.get('files', {})) == {'gpn.npy', 'gpn128.npy'}, 'GPN cache files mismatch')
        for name, shape in gpn_shapes.items():
            path = gpn_folder / (name + '.npy')
            require(path.is_file() and sha(path) == gpn_meta['files'][name + '.npy'], 'GPN file SHA-256 mismatch: ' + str(path))
            array = np.load(path, allow_pickle=False, mmap_mode='r')
            require(
                array.dtype == np.float32 and array.shape == shape and not array.flags.writeable and bool(np.isfinite(array).all()),
                'GPN cache shape/dtype/finite mismatch: ' + str(path),
            )
            arrays[name] = array

    return arrays


def build_combined_graph_features_manifest():
    receipts = read_json(REPO_ROOT / 'features' / 'feature_manifest_93bp.json')
    gpn_meta = read_json(_resolve_gpn_feature_root() / '93' / 'gpn' / 'COMPLETE.json')
    combined = {family: receipts[family] for family in BASE_FAMILIES}
    combined['gpn'] = gpn_meta
    return combined


class CorrectedArm:
    def __init__(self, windows, arrays, annotation, length, device, training_config=None, variant_config=None):
        require(annotation.shape == (len(windows), len(COLUMNS)), 'corrected13 needs thirteen columns per graph')
        self.windows = windows
        self.arrays = arrays
        self.annotation = annotation
        self.length = length
        self.device = device
        self.training_config = training_config
        self.variant_config = variant_config or {
            'annotation_mode': 'conditioned13',
            'feature_mask': (True, True, True),
            'topology': 'frozen',
            'shuffle_edge_attributes': False,
            'shuffle_positions': False,
            'perturbation_seed': 20230226,
        }

    def fit(self, train, valid, rounds, folder):
        from models import StartGATE_training as graph_training
        return graph_training.fit(
            self.windows, self.arrays, self.annotation, self.length, True,
            train, valid, rounds, self.device, folder, self.training_config,
            variant_config=self.variant_config,
        )

    def predict(self, indices, folder):
        from models import StartGATE_training as graph_training
        return graph_training.load_fit(
            self.windows, self.arrays, self.annotation, self.length, True,
            folder, indices, self.device, self.training_config,
            variant_config=self.variant_config,
        )


def open_arm(length, rows, out, training_config=None, variant_config=None):
    require(
        isinstance(variant_config, dict) and variant_config.get('name'),
        'variant-aware corrected13 adapter requires a candidate configuration',
    )
    variant_config = json.loads(json.dumps(variant_config))
    summary, windows, annotation = load_inputs(length, rows, keep_windows=True)
    with timed(out, 'feature_reuse', graph_bp=length, families=list(WIDTHS)):
        arrays = check_cache(length, require_gpn=True)
    write_json(Path(out) / 'GRAPH_FEATURES.json', build_combined_graph_features_manifest())
    write_json(Path(out) / 'CORRECTED_INPUTS.json', summary)
    write_json(Path(out) / 'VARIANT_CONFIG.json', variant_config)
    return CorrectedArm(windows, arrays, annotation, length, 'cuda:0', training_config, variant_config)
