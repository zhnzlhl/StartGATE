"""Generate Tables 6 and 7 on the unified 93 bp + 93 bp annotation (13/13 active) 877 holdout."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import argparse
import csv
import math
import os
import queue
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
if str(PACKAGE) not in sys.path:
    sys.path.insert(0, str(PACKAGE))

from src.common import METRICS, PROTOCOL, metrics, read_json, require, sha, table, write_json, write_table
from src.data_loader import load_data
from src.nested_cv_evaluator import Protocol, check_files, fingerprint, group_identity, open_arm
from src.ablation_reporter import validate_candidate
from src.gpn_free_reuse import reuse_holdout877_gpn_free
from src.candidate_runner import candidate_items, candidate_signature

BASELINE = 'startgate'
INPUTS = (
    BASELINE, 'input_no_annotation13', 'input_no_gpn_msa', 'input_no_hyenadna',
    'input_no_calm', 'input_no_three_features',
)
STRUCTURES = (
    BASELINE, 'structure_shuffle_edge_attr', 'structure_shuffle_position',
    'structure_no_edge_attr_star', 'structure_no_edge_attr_chain',
)
CONTROLS = INPUTS[1:] + STRUCTURES[1:]
LABELS = dict(zip((BASELINE,) + CONTROLS, (
    'StartGATE', '删除13项注释', '删除GPN-MSA特征', '删除HyenaDNA特征',
    '删除CaLM特征', '删除三类序列特征', '打乱边属性对应', '打乱位置对应',
    '无边属性星形图', '无边属性链式图',
)))


def identity_for(item, data, scope):
    rows, fixed, nested = data
    cfg = item['training_config']
    signature = candidate_signature(item['name'], item['variant'], cfg)
    return group_identity('corrected13', 93, rows, fixed, nested, signature, cfg, item['variant'], scope)


def audit_development(dev, data, items):
    require(tuple(items) == (BASELINE,) + CONTROLS, 'candidate matrix changed')
    for name, item in items.items():
        validate_candidate(dev / name, name, 'development')
        require(
            read_json(dev / name / 'IDENTITY.json') == identity_for(item, data, 'development'),
            'development protocol or split differs: ' + name,
        )


def read_holdout(folder, data):
    rows, fixed, _ = data
    marker = read_json(folder / 'COMPLETE.json')
    check_files(folder, marker['signature'], ['METRICS.json', 'predictions.csv', 'TIME.json'])
    records = table(folder / 'predictions.csv', ',')
    require(len(records) == len(fixed['test']) == 877, 'holdout row count: ' + str(folder))
    for record, index in zip(records, fixed['test']):
        src = rows[index]
        require(
            all(record[k] == str(src[k]) for k in ('dataset_row', 'variant_id', 'Label', 'group')),
            'holdout row/order mismatch: ' + str(folder),
        )
    scores = metrics([int(r['Label']) for r in records], [float(r['probability']) for r in records])
    saved = read_json(folder / 'METRICS.json')
    require(
        all(math.isclose(v, saved[k], rel_tol=1e-10, abs_tol=1e-12) for k, v in scores.items()),
        'predictions and saved metrics differ: ' + str(folder),
    )
    return scores, records


def run_control(name, out, item, data):
    rows, fixed, nested = data
    folder = out / name
    identity = identity_for(item, data, 'final')
    if (folder / 'IDENTITY.json').exists():
        require(identity == read_json(folder / 'IDENTITY.json'), 'existing result identity differs: ' + name)
    else:
        require(not folder.exists() or not any(folder.iterdir()), 'unidentified nonempty directory: ' + str(folder))
        write_json(folder / 'IDENTITY.json', identity)
    if (folder / 'HOLDOUT_COMPLETE.json').is_file() and (folder / 'final' / 'independent_test' / 'COMPLETE.json').is_file():
        return
    cfg, variant = identity['training_config'], identity['variant_config']
    adapter = open_arm('corrected13', 93, rows, folder, cfg, variant)
    job = Protocol(folder, identity, rows, adapter, cfg, variant)
    selections, rounds = [], []
    for fold in nested['outer']:
        unit = 'final/selection_%d' % fold['outer_fold']
        selections.append(unit)
        rounds.append(job.fit(unit, fold['train_indices'], fold['eval_indices']))
    duration = int(statistics.median(rounds))
    job.fit('final/refit', fixed['train'], rounds=duration, sources=selections)
    job.evaluate('final/independent_test', fixed['test'], ['final/refit'])
    write_json(
        folder / 'HOLDOUT_COMPLETE.json',
        dict(
            name=name, protocol=PROTOCOL, scope='fixed_holdout_followup', fits=6, n=877,
            identity_sha256=fingerprint(identity), refit_rounds=duration, unit_marker_sha256=job.units,
        ),
    )


def final_source(args, name):
    root = args.baseline if name == BASELINE else args.results
    return root / name / 'final' / 'independent_test'


def finish_tables(args, data):
    scores, paired, sources = {}, [], {}
    for name in (BASELINE,) + CONTROLS:
        source = final_source(args, name)
        if name != BASELINE:
            completed = read_json(args.results / name / 'HOLDOUT_COMPLETE.json')
            require(
                completed['name'] == name
                and completed['unit_marker_sha256']['final/independent_test'] == sha(source / 'COMPLETE.json'),
                'completion mismatch: ' + name,
            )
        values, records = read_holdout(source, data)
        scores[name] = dict(
            configuration=LABELS[name], candidate=name, n=values['n'],
            positive=values['TP'] + values['FN'], negative=values['TN'] + values['FP'],
        )
        scores[name].update((key, values[key]) for key in (*METRICS, 'TN', 'FP', 'FN', 'TP'))
        paired.extend(dict(candidate=name, **r) for r in records)
        sources[name] = dict(path=str(source), predictions_sha256=sha(source / 'predictions.csv'))
    reports = args.results / 'tables'
    reports.mkdir(parents=True, exist_ok=True)
    for filename, names in [('table6_input_877.csv', INPUTS), ('table7_structure_877.csv', STRUCTURES)]:
        with (reports / (filename + '.partial')).open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(scores[BASELINE]))
            writer.writeheader()
            writer.writerows(scores[name] for name in names)
        os.replace(reports / (filename + '.partial'), reports / filename)
    write_table(reports / 'predictions_877_all_configs.csv', paired, ',')
    write_json(
        args.results / 'COMPLETE.json',
        dict(
            status='complete', protocol=PROTOCOL, selected_on_development=BASELINE, n=877, controls=9,
            table6_rows=len(INPUTS), table7_rows=len(STRUCTURES), sources=sources,
            table_hashes={p.name: sha(p) for p in sorted(reports.glob('*.csv'))},
        ),
    )


def check_devices(gpus):
    import torch
    import torch_geometric  # noqa: F401
    require(
        len(gpus) == len(set(gpus)) and all(0 <= gpu < torch.cuda.device_count() for gpu in gpus),
        'requested CUDA devices unavailable',
    )


def run_workers(args):
    work = queue.Queue()
    for name in CONTROLS:
        work.put(name)
    logs = args.results / 'logs'
    logs.mkdir(parents=True, exist_ok=True)

    def worker(gpu):
        env = os.environ.copy()
        env.update(
            CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER='PCI_BUS_ID',
            OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
        )
        failed = []
        while True:
            try:
                name = work.get_nowait()
            except queue.Empty:
                return failed
            print('[HOLDOUT START] %s gpu=%s' % (name, gpu), flush=True)
            command = [
                sys.executable, '-u', '-B', str(Path(__file__).resolve()), 'worker',
                '--candidate', name, '--results', str(args.results),
                '--dev', str(args.dev), '--baseline', str(args.baseline),
            ]
            with (logs / (name + '.log')).open('a', encoding='utf-8') as log:
                result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            print('[HOLDOUT DONE] %s gpu=%s exit=%s' % (name, gpu, result.returncode), flush=True)
            if result.returncode:
                failed.append(name)

    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        failures = [name for group in pool.map(worker, args.gpus) for name in group]
    require(not failures, 'inspect logs for failed controls: ' + ', '.join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('check', 'run', 'worker', 'report'))
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--dev', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--gpus', nargs='+', type=int, default=[1, 3, 0, 2])
    parser.add_argument('--candidate', choices=CONTROLS)
    parser.add_argument('--reuse-from', type=Path, default=None)
    args = parser.parse_args()
    data = load_data()
    items = {i['name']: i for i in candidate_items()}
    if args.action == 'worker':
        require(args.candidate is not None, 'worker requires a candidate')
        run_control(args.candidate, args.results, items[args.candidate], data)
        return
    audit_development(args.dev, data, items)
    validate_candidate(args.baseline / BASELINE, BASELINE, 'final')
    require(
        read_json(args.baseline / BASELINE / 'IDENTITY.json') == identity_for(items[BASELINE], data, 'final'),
        'final StartGATE training configuration or split differs',
    )
    baseline, _ = read_holdout(final_source(args, BASELINE), data)
    print(
        '[CHECK] 10 development configs; frozen StartGATE n=877 AUPR=%.9f AUROC=%.9f' % (baseline['AUPR'], baseline['AUROC']),
        flush=True,
    )
    if args.action == 'check':
        from features.feature_cache_loader import check_cache, check_inputs
        check_devices(args.gpus)
        check_inputs(93, data[0])
        check_cache(93)
        print('[CHECK] CUDA, PyG, frozen 93 bp cache and unified 93 bp annotations verified', flush=True)
        return
    if args.action == 'run':
        import fcntl  # Linux server only.
        args.results.mkdir(parents=True, exist_ok=True)
        with (args.results / '.run.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                sys.exit('A holdout launcher is already running in this result directory.')
            check_devices(args.gpus)
            if args.reuse_from is not None:
                reuse_holdout877_gpn_free(args.reuse_from, args.results)
            run_workers(args)
            finish_tables(args, data)
    else:
        finish_tables(args, data)
    print('[HOLDOUT COMPLETE] ' + str(args.results / 'tables'), flush=True)


if __name__ == '__main__':
    main()
