"""Load the frozen relationship-group split in original global row order."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from src.common import HERE, read_json, require, sha, table, validate_splits


VERIFICATION_SHA256 = '4e3a1634ad068d1b28ae956100dc127aca245cbe8ec5ed96355608e57867d3bd'


def load_data():
    inputs = HERE / 'inputs'
    receipt = inputs / 'verification.json'
    require(sha(receipt) == VERIFICATION_SHA256, 'frozen split receipt changed')
    verification = read_json(receipt)
    for name, digest in verification['file_sha256'].items():
        require(sha(inputs / name) == digest, 'frozen split file changed: ' + name)
    rows = table(inputs / 'train.tsv') + table(inputs / 'independent_test.tsv')
    for row in rows:
        for key in ('dataset_row', 'Label', 'group', 'split_fold', 'source_group'):
            row[key] = int(row[key])
    rows.sort(key=lambda row: row['dataset_row'])
    require([row['dataset_row'] for row in rows] == list(range(4383)), 'global row order')
    require(len({row['variant_id'] for row in rows}) == len(rows), 'variant identities')
    fixed = read_json(inputs / 'fixed_split.json')
    nested = read_json(inputs / 'nested_splits.json')
    require(fixed['independent_fold'] == 1, 'independent fold identity')
    require({row['dataset_row'] for row in rows if row['split_fold'] == 1} == set(fixed['test']), 'test membership')
    validate_splits(rows, fixed, nested)
    return rows, fixed, nested
