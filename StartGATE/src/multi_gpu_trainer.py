"""Run corrected13 tuning candidates concurrently on physical GPUs with verified GPN-free reuse."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from src.common import PROTOCOL, read_json, require, write_json
from src.gpn_free_reuse import reuse_development_gpn_free
from src.candidate_runner import candidate_items, write_tuning_manifest


HERE = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = HERE / 'outputs' / 'startgate_unified93_gpn64'
DEFAULT_GPUS = ('1', '3', '0', '2')


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def runtime_preflight(gpus):
    try:
        import torch
        import torch_geometric  # noqa: F401
    except Exception as error:
        raise SystemExit('multi-GPU training requires an environment with PyTorch and PyG: %s' % error)
    if not torch.cuda.is_available():
        raise SystemExit('multi-GPU training requires CUDA-enabled PyTorch')
    require(
        len(gpus) > 0 and len(gpus) == len(set(gpus)) and all(0 <= int(g) < torch.cuda.device_count() for g in gpus),
        f'requested CUDA devices {gpus} unavailable (device_count={torch.cuda.device_count()})',
    )


def selected_items(names):
    items = candidate_items()
    known = {item['name']: item for item in items}
    selected = list(names) if names else [item['name'] for item in items]
    require(len(selected) == len(set(selected)), 'duplicate candidate name')
    require(set(selected) <= set(known), 'unknown candidate: ' + ', '.join(sorted(set(selected) - set(known))))
    return [known[name] for name in selected]


def run_candidate(results_root, item, gpu, log_root, scope):
    name = item['name']
    log_path = Path(log_root) / (name + '.log')
    env = os.environ.copy()
    env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[key] = '1'
    command = [sys.executable, '-B', str(HERE / 'src' / 'candidate_runner.py'),
               '--results', str(results_root), '--candidate', name, '--scope', scope,
               '--no-manifest', '--no-summary']
    started = time.monotonic()
    event = dict(candidate=name, gpu=str(gpu), command=command,
                 started_utc=utc_now(), status='running')
    with log_path.open('w', encoding='utf-8') as log:
        process = subprocess.run(command, cwd=str(HERE), env=env,
                                 stdout=log, stderr=subprocess.STDOUT)
    event.update(finished_utc=utc_now(), elapsed_seconds=time.monotonic() - started,
                 returncode=process.returncode,
                 status='complete' if process.returncode == 0 else 'failed')
    return event


def run_worker(results_root, work, gpu, log_root, events, lock, scope):
    while True:
        try:
            item = work.get_nowait()
        except queue.Empty:
            return
        try:
            print('[START] candidate=%s gpu=%s' % (item['name'], gpu), flush=True)
            event = run_candidate(results_root, item, gpu, log_root, scope)
            with lock:
                events.append(event)
                with (Path(results_root) / 'multi_gpu_events.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(event, ensure_ascii=False) + '\n')
            print('[DONE] candidate=%s gpu=%s status=%s elapsed=%.1f s' %
                  (event['candidate'], event['gpu'], event['status'], event['elapsed_seconds']), flush=True)
        finally:
            work.task_done()


def aggregate(results_root, items, events, scope):
    summaries = []
    for item in items:
        path = Path(results_root) / item['name'] / 'SUMMARY.json'
        require(path.is_file(), 'missing candidate summary: ' + str(path))
        summaries.append(dict(name=item['name'], config=item['training_config'], summary=read_json(path)))
    write_json(Path(results_root) / 'candidate_summaries.json', summaries)
    write_json(Path(results_root) / 'MULTI_GPU_SUMMARY.json', {
        'protocol': PROTOCOL,
        'scope': scope,
        'gpus': sorted({event['gpu'] for event in events}),
        'candidates': [item['name'] for item in items],
        'events': events,
    })
    return summaries


def _is_candidate_done(results_root, name):
    comp = Path(results_root) / name / 'COMPLETE.json'
    ident = Path(results_root) / name / 'IDENTITY.json'
    summ = Path(results_root) / name / 'SUMMARY.json'
    if not (comp.is_file() and ident.is_file() and summ.is_file()):
        return False
    try:
        return read_json(comp).get('protocol') == PROTOCOL and read_json(ident).get('protocol') == PROTOCOL
    except Exception:
        return False


def run(results_root, gpus, names=None, scope='development', reuse_from=None):
    runtime_preflight(gpus)
    results_root = Path(results_root)
    results_root.mkdir(parents=True, exist_ok=True)
    items = selected_items(names)
    require(scope in ('development', 'final'), 'invalid evaluation scope')
    if scope == 'final':
        require(names and len(names) == 1, 'final scope requires exactly one candidate')
    if scope == 'development' and reuse_from is not None:
        reuse_development_gpn_free(Path(reuse_from), results_root)
    write_tuning_manifest(results_root, items, scope)
    log_root = results_root / 'logs'
    log_root.mkdir(parents=True, exist_ok=True)
    work = queue.Queue()
    skipped = []
    for item in items:
        if _is_candidate_done(results_root, item['name']):
            skipped.append(item['name'])
        else:
            work.put(item)
    if skipped:
        print('[MULTI_GPU SKIP] Already verified/reused: %s' % ', '.join(skipped), flush=True)
    events = [dict(candidate=n, gpu='reused_or_cached', status='complete', elapsed_seconds=0.0) for n in skipped]
    lock = threading.Lock()
    if not work.empty():
        with ThreadPoolExecutor(max_workers=len(gpus)) as executor:
            futures = [executor.submit(run_worker, results_root, work, gpu, log_root, events, lock, scope)
                       for gpu in gpus]
            for future in futures:
                future.result()
    failures = [event for event in events if event['status'] != 'complete']
    write_json(results_root / 'MULTI_GPU_STATUS.json', {
        'status': 'failed' if failures else 'complete',
        'gpus': list(map(str, gpus)),
        'scope': scope,
        'candidates': [item['name'] for item in items],
        'failed_candidates': [event['candidate'] for event in failures],
    })
    print('[MULTI_GPU] status=%s completed=%d failed=%d' %
          ('failed' if failures else 'complete', len(events) - len(failures), len(failures)), flush=True)
    require(not failures, 'candidate processes failed: ' + ', '.join(event['candidate'] for event in failures))
    return aggregate(results_root, items, events, scope)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, default=DEFAULT_RESULTS)
    parser.add_argument('--gpus', nargs='+', default=list(DEFAULT_GPUS))
    parser.add_argument('--candidate', action='append')
    parser.add_argument('--scope', choices=('development', 'final'), default='development')
    parser.add_argument('--reuse-from', type=Path, default=None)
    args = parser.parse_args()
    run(args.results, args.gpus, args.candidate, args.scope, reuse_from=args.reuse_from)


if __name__ == '__main__':
    main()
