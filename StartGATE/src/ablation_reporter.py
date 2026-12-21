"""Verify and summarize the 93 bp plus 48 nt candidate matrix."""

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import argparse
import csv
import json
from pathlib import Path

from src.common import METRICS, read_json, require, write_json
from models.experiment_config import CANDIDATE_NAMES, candidate_config


DEVELOPMENT_SCOPES = ('outer5_mean_sd', 'OOF')
FINAL_SCOPES = ('outer5_mean_sd', 'OOF', 'independent_test')


def _rows(summary):
    return {row['scope']: row for row in summary['metrics_summary']}


def validate_candidate(path, name, scope):
    path = Path(path)
    require((path / 'COMPLETE.json').is_file(), 'missing candidate completion: ' + str(path))
    identity = read_json(path / 'IDENTITY.json')
    expected_variant = json.loads(json.dumps(candidate_config(name)))
    require(identity['scope'] == scope and identity['variant_config'] == expected_variant,
            'candidate identity mismatch: ' + name)
    summary = read_json(path / 'SUMMARY.json')
    metrics = _rows(summary)
    expected_scopes = DEVELOPMENT_SCOPES if scope == 'development' else FINAL_SCOPES
    require(tuple(metrics) == expected_scopes, 'candidate scopes changed: ' + name)
    expected_counts = (30, 5, 1, 0) if scope == 'development' else (36, 5, 1, 1)
    require((summary['fits'], summary['outer_evaluations'], summary['oof_evaluations'],
             summary['independent_evaluations']) == expected_counts,
            'candidate unit counts changed: ' + name)
    require(metrics['OOF']['n'] == 3506 and metrics['outer5_mean_sd']['n'] == 3506,
            'development sample count changed: ' + name)
    if scope == 'development':
        require('independent_test' not in metrics, 'development candidate contains independent test')
    else:
        require(metrics['independent_test']['n'] == 877, 'independent test sample count changed: ' + name)
    return summary


def collect(results_root, scope='development', names=None):
    results_root = Path(results_root)
    selected = list(names) if names else list(CANDIDATE_NAMES)
    require(scope in ('development', 'final'), 'invalid reporting scope')
    require(selected and len(selected) == len(set(selected)), 'duplicate candidate name')
    require(set(selected) <= set(CANDIDATE_NAMES), 'unknown candidate')
    records = []
    for name in selected:
        summary = validate_candidate(results_root / name, name, scope)
        metrics = _rows(summary)
        row = dict(name=name, scope=scope, fits=summary['fits'],
                   outer_AUPR=metrics['outer5_mean_sd']['AUPR'],
                   outer_AUROC=metrics['outer5_mean_sd']['AUROC'],
                   OOF_AUPR=metrics['OOF']['AUPR'],
                   OOF_AUROC=metrics['OOF']['AUROC'])
        if scope == 'final':
            row.update(independent_AUPR=metrics['independent_test']['AUPR'],
                       independent_AUROC=metrics['independent_test']['AUROC'])
        records.append(row)
    return records


def select_development(records):
    require(records, 'no candidate records')
    ranked = sorted(records, key=lambda row: (-row['OOF_AUPR'], -row['OOF_AUROC'], row['name']))
    return ranked[0]['name'], ranked


def write_csv(path, records):
    require(records, 'no records to write')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--scope', choices=('development', 'final'), default='development')
    parser.add_argument('--candidate', action='append')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    records = collect(args.results, args.scope, args.candidate)
    selected, ranked = select_development(records) if args.scope == 'development' else (None, records)
    output = args.output or args.results
    write_csv(output / ('candidate_results_%s.csv' % args.scope), ranked)
    payload = {'scope': args.scope, 'candidates': records, 'development_selection': selected}
    write_json(output / ('RESULTS_SUMMARY_%s.json' % args.scope), payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
