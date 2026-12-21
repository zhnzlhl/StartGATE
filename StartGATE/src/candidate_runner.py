"""Run unified 93 bp graph + 93 bp annotation (13/13 active) GAT candidates."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import argparse
import hashlib
import json
from pathlib import Path

from src.common import ANNOTATION_NT, PROTOCOL, require, write_json
from src.data_loader import load_data
from models.experiment_config import BASE_TRAINING_CONFIG, CANDIDATE_NAMES, candidate_config

HERE = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = HERE / 'outputs' / 'startgate_unified93_gpn64'


def candidate_configs():
    return [(name, candidate_config(name)) for name in CANDIDATE_NAMES]


def config_slug(config):
    payload = json.dumps(config, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()[:12]


def candidate_items():
    items = []
    for name, variant in candidate_configs():
        training_config = json.loads(json.dumps(BASE_TRAINING_CONFIG))
        items.append({
            'name': name, 'variant': variant, 'training_config': training_config,
            'config_slug': config_slug({'variant': variant, 'training': training_config}),
        })
    return items


def write_tuning_manifest(results_root, candidates, scope='development'):
    write_json(Path(results_root) / 'TUNING_MANIFEST.json', {
        'arm': 'corrected13', 'graph_bp': 93, 'annotation_nt': ANNOTATION_NT,
        'scope': scope,
        'selection_rule': 'development nested folds only; independent_test is final confirmation',
        'protocol': PROTOCOL,
        'candidates': candidates,
    })


def dry_run(results_root, selected=None):
    results_root = Path(results_root)
    candidates = candidate_items()
    known = {item['name'] for item in candidates}
    chosen = list(selected) if selected else list(CANDIDATE_NAMES)
    require(len(chosen) == len(set(chosen)), 'duplicate candidate name')
    require(set(chosen) <= known, 'unknown candidate: ' + ', '.join(sorted(set(chosen) - known)))
    selected_items = [item for item in candidates if item['name'] in chosen]
    results_root.mkdir(parents=True, exist_ok=True)
    write_tuning_manifest(results_root, selected_items, 'development')
    write_json(results_root / 'DRY_RUN.json', {
        'scope': 'development',
        'candidates': chosen,
        'independent_test': 'deferred until final candidate confirmation',
        'status': 'pass',
    })
    for item in selected_items:
        print('%s annotation=%s features=%s topology=%s shuffle_edge=%s shuffle_position=%s' % (
            item['name'], item['variant']['annotation_mode'], item['variant']['feature_mask'],
            item['variant']['topology'], item['variant']['shuffle_edge_attributes'],
            item['variant']['shuffle_positions'],
        ), flush=True)
    return selected_items


def candidate_signature(name, variant, config):
    payload = json.dumps(
        {'candidate': name, 'variant': variant, 'config': config, 'protocol': PROTOCOL},
        sort_keys=True, separators=(',', ':'), allow_nan=False,
    ).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def run_candidates(results_root, selected=None, scope='development', write_manifest=True, write_summary=True):
    from src.nested_cv_evaluator import run_group
    from models.StartGATE_training import normalize_training_config

    rows, fixed, nested = load_data()
    require(len(rows) == 4383 and len(fixed['train']) == 3506 and len(fixed['test']) == 877, 'unexpected frozen split size')
    results_root = Path(results_root)
    results_root.mkdir(parents=True, exist_ok=True)
    candidates = candidate_items()
    require(scope in ('development', 'final'), 'invalid evaluation scope')
    if scope == 'final':
        require(selected and len(selected) == 1, 'final scope requires exactly one candidate')
    chosen = set(selected) if selected else None
    if write_manifest:
        manifest_candidates = [item for item in candidates if chosen is None or item['name'] in chosen]
        write_tuning_manifest(results_root, manifest_candidates, scope)
    summaries = []
    for item in candidates:
        name, variant = item['name'], item['variant']
        config = normalize_training_config(item['training_config'])
        if chosen is not None and name not in chosen:
            continue
        output = results_root / name
        result = run_group(
            'corrected13', 93, rows, fixed, nested, output,
            candidate_signature(name, variant, config), config, variant, scope,
        )
        scopes = {row['scope']: row for row in result['metrics_summary']}
        summaries.append({'name': name, 'config': config, 'summary': result})
        independent = scopes.get('independent_test')
        test_values = (independent['AUPR'], independent['AUROC']) if independent else (float('nan'), float('nan'))
        print('%s outer AUPR=%.6f AUROC=%.6f OOF AUPR=%.6f AUROC=%.6f independent_test AUPR=%s AUROC=%s' % (
            name,
            scopes['outer5_mean_sd']['AUPR'], scopes['outer5_mean_sd']['AUROC'],
            scopes['OOF']['AUPR'], scopes['OOF']['AUROC'],
            ('%.6f' % test_values[0]) if independent else 'deferred',
            ('%.6f' % test_values[1]) if independent else 'deferred',
        ), flush=True)
    if write_summary:
        write_json(results_root / 'candidate_summaries.json', summaries)
    return summaries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, default=DEFAULT_RESULTS)
    parser.add_argument('--candidate', action='append')
    parser.add_argument('--no-manifest', action='store_true')
    parser.add_argument('--no-summary', action='store_true')
    parser.add_argument('--scope', choices=('development', 'final'), default='development')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.dry_run:
        dry_run(args.results, args.candidate)
        raise SystemExit(0)
    run_candidates(
        args.results, args.candidate, args.scope,
        write_manifest=not args.no_manifest, write_summary=not args.no_summary,
    )


if __name__ == '__main__':
    main()
