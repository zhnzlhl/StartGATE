"""Validate unified 93 bp graph, 93 bp annotation inputs, and base/GPN caches."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import argparse

from src.common import ANNOTATION_NT, require
from features.feature_cache_loader import check_cache, check_inputs
from src.data_loader import load_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs-only', action='store_true')
    parser.add_argument('--base-only', action='store_true')
    args = parser.parse_args()
    rows, _, _ = load_data()
    summary = check_inputs(93, rows)
    if not args.inputs_only:
        check_cache(93, require_gpn=not args.base_only)
    require(
        summary['rows'] == 4383 and summary['graph_bp'] == 93 and summary['annotation_nt'] == ANNOTATION_NT,
        'unexpected 93 bp graph + 93 bp annotation input',
    )
    mode = 'inputs_only' if args.inputs_only else ('base_cache_only' if args.base_only else 'full_cache_with_pos64_gpn')
    print(f'TUNING INPUTS PASS ({mode}) rows=4383 development=3506 independent_test=877 annotation=13x93')


if __name__ == '__main__':
    main()
