"""Stage 0: 4-GPU sharded GPN-MSA re-extraction for 4,383 modeling variants using base = pos - 64."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import argparse
import hashlib
import json
import os
import queue
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

PKG = Path(__file__).resolve().parents[1]
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from src.common import DATA_ROOT, PROTOCOL, read_json, require, sha, write_json
from features.sequence_coevolution_prepare import GPNRunner, checked, load_msa, read_windows

TOTAL_ROWS = 4383
LENGTH_NT = 93
NUM_SHARDS = 32
DEFAULT_GPN_FEATURE_ROOT = Path(os.environ.get('STARTGATE_GPN_FEATURES', str(Path(__file__).resolve().parents[1] / 'features_cache' / 'gpn_pos64')))


def default_windows_path() -> Path:
    return DATA_ROOT / 'inputs' / 'graph' / 'windows' / ('windows_%d.jsonl.gz' % LENGTH_NT)


def gpn_cache_dir(gpn_feature_root: Path) -> Path:
    return Path(gpn_feature_root) / str(LENGTH_NT) / 'gpn'


def verify_gpn_cache_complete(gpn_feature_root: Path, windows_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    wpath = Path(windows_path) if windows_path is not None else default_windows_path()
    folder = gpn_cache_dir(gpn_feature_root)
    marker_path = folder / 'COMPLETE.json'
    if not marker_path.is_file():
        return None
    try:
        meta = read_json(marker_path)
    except Exception:
        return None
    if meta.get('protocol') != PROTOCOL:
        return None
    if meta.get('gpn_window_offset') != 'pos-64' or int(meta.get('variant_block_index', -1)) != 63:
        return None
    if int(meta.get('rows', -1)) != TOTAL_ROWS or int(meta.get('length', -1)) != LENGTH_NT:
        return None
    if meta.get('windows_sha256') != sha(wpath):
        return None
    files = meta.get('files', {})
    if set(files) != {'gpn.npy', 'gpn128.npy'}:
        return None
    expected_shapes = {'gpn.npy': (TOTAL_ROWS, LENGTH_NT, 768), 'gpn128.npy': (TOTAL_ROWS, 128, 768)}
    for fname, shape in expected_shapes.items():
        fpath = folder / fname
        if not fpath.is_file() or sha(fpath) != files[fname]:
            return None
        arr = np.load(fpath, allow_pickle=False, mmap_mode='r')
        if arr.dtype != np.float32 or arr.shape != shape or not bool(np.isfinite(arr).all()):
            return None
    return meta


def verify_shard_complete(shard_dir: Path, expected_start: int, expected_end: int, windows_sha256: str) -> Optional[Dict[str, Any]]:
    done_path = shard_dir / 'DONE.marker'
    manifest_path = shard_dir / 'manifest.json'
    if not (done_path.is_file() and manifest_path.is_file()):
        return None
    try:
        m = read_json(manifest_path)
    except Exception:
        return None
    if m.get('protocol') != PROTOCOL or m.get('gpn_window_offset') != 'pos-64':
        return None
    if int(m.get('variant_block_index', -1)) != 63:
        return None
    if m.get('windows_sha256') != windows_sha256:
        return None
    if m.get('rows') != list(range(expected_start, expected_end)):
        return None
    n = expected_end - expected_start
    expected_shapes = {'gpn.npy': (n, LENGTH_NT, 768), 'gpn128.npy': (n, 128, 768)}
    files = m.get('files', {})
    if set(files) != {'gpn.npy', 'gpn128.npy'}:
        return None
    for fname, shape in expected_shapes.items():
        fp = shard_dir / fname
        if not fp.is_file() or sha(fp) != files[fname]:
            return None
        arr = np.load(fp, allow_pickle=False, mmap_mode='r')
        if arr.dtype != np.float32 or arr.shape != shape:
            return None
    return m


def run_worker(args: argparse.Namespace) -> Dict[str, Any]:
    import torch

    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    windows = read_windows(args.windows, expected_rows=TOTAL_ROWS)
    win_sha = sha(args.windows)
    start = int(args.start)
    end = int(args.end)
    require(0 <= start < end <= TOTAL_ROWS, f'invalid slice {start}:{end}')

    existing = verify_shard_complete(args.shard_dir, start, end, win_sha)
    if existing is not None:
        return existing

    runtime: Dict[str, Any] = {}
    msa = load_msa(args.msa)
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    runner = GPNRunner.from_args(args.gpn_model, msa, args.fasta, device, runtime)

    n = end - start
    gpn_arr = np.empty((n, LENGTH_NT, 768), dtype=np.float32)
    gpn128_arr = np.empty((n, 128, 768), dtype=np.float32)
    t0 = time.perf_counter()
    for out_idx, row_idx in enumerate(range(start, end)):
        w = windows[row_idx]
        require(int(w['dataset_row']) == row_idx, f'row index mismatch at {row_idx}')
        res = runner.prepare_baseline(w)
        require(res.get('gpn_window_offset') == 'pos-64' and int(res.get('variant_block_index', -1)) == 63, 'pos-64 invariant violation')
        require(int(res['base']) == int(w['original_pos']) - 64, 'base != pos - 64')
        gpn_arr[out_idx] = checked(res['gpn'], (LENGTH_NT, 768))
        gpn128_arr[out_idx] = checked(res['gpn128'], (128, 768))

    args.shard_dir.mkdir(parents=True, exist_ok=True)
    files_meta: Dict[str, str] = {}
    for fname, arr in (('gpn.npy', gpn_arr), ('gpn128.npy', gpn128_arr)):
        fpath = args.shard_dir / fname
        tmp = args.shard_dir / (fname + '.partial.npy')
        np.save(tmp, arr)
        os.replace(tmp, fpath)
        files_meta[fname] = sha(fpath)

    manifest = {
        'protocol': PROTOCOL,
        'gpn_window_offset': 'pos-64',
        'variant_block_index': 63,
        'shard_id': int(args.shard_id),
        'rows': list(range(start, end)),
        'windows_sha256': win_sha,
        'fasta_sha256': sha(args.fasta),
        'files': files_meta,
        'gpn_source_sha256': runtime.get('gpn_source_sha256'),
        'elapsed_sec': round(time.perf_counter() - t0, 2),
    }
    write_json(args.shard_dir / 'manifest.json', manifest)
    (args.shard_dir / 'DONE.marker').write_text('ok\n', encoding='utf-8')
    print(f"[GPN SHARD DONE] shard_{int(args.shard_id):02d} rows={start}:{end} elapsed={manifest['elapsed_sec']}s", flush=True)
    return manifest


def _worker_env(gpu: int) -> Dict[str, str]:
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES=str(gpu),
        CUDA_DEVICE_ORDER='PCI_BUS_ID',
        PYTHONHASHSEED='0',
        OPENBLAS_NUM_THREADS='1',
        MKL_NUM_THREADS='1',
        OMP_NUM_THREADS='1',
        NUMEXPR_NUM_THREADS='1',
        PYTHONPATH=str(PKG) + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else ''),
    )
    return env


def run_extract_4383(args: argparse.Namespace) -> Dict[str, Any]:
    wpath = Path(args.windows)
    existing = verify_gpn_cache_complete(args.gpn_feature_root, wpath)
    if existing is not None:
        print(f'[STAGE 0 SKIP] Verified pos-64 4,383-variant GPN cache already exists at {gpn_cache_dir(args.gpn_feature_root)}', flush=True)
        write_json(args.work_dir / 'GPN64_COMPLETE.json', existing)
        return existing

    args.work_dir.mkdir(parents=True, exist_ok=True)
    shard_root = args.work_dir / 'shards'
    logs_dir = args.work_dir / 'logs'
    shard_root.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    win_sha = sha(wpath)
    num_shards = int(args.num_shards)
    work: queue.Queue = queue.Queue()
    shard_specs: List[tuple] = []
    cached = 0
    for sid in range(num_shards):
        start = TOTAL_ROWS * sid // num_shards
        end = TOTAL_ROWS * (sid + 1) // num_shards
        sdir = shard_root / f'shard_{sid:02d}'
        spec = (sid, start, end, sdir)
        shard_specs.append(spec)
        if verify_shard_complete(sdir, start, end, win_sha) is not None:
            cached += 1
        else:
            work.put(spec)

    print(
        f'[STAGE 0 DISPATCH] total_rows={TOTAL_ROWS}, shards={num_shards}, cached={cached}, remaining={work.qsize()}, gpus={args.gpus}',
        flush=True,
    )

    def _run_gpu(gpu: int) -> List[str]:
        failures: List[str] = []
        env = _worker_env(gpu)
        while True:
            try:
                sid, start, end, sdir = work.get_nowait()
            except queue.Empty:
                return failures
            cmd = [
                sys.executable, '-u', '-B', str(Path(__file__).resolve()), 'worker',
                '--shard-id', str(sid),
                '--start', str(start),
                '--end', str(end),
                '--shard-dir', str(sdir),
                '--windows', str(wpath),
                '--fasta', str(args.fasta),
                '--msa', str(args.msa),
                '--gpn-model', str(args.gpn_model),
            ]
            with (logs_dir / f'gpn_shard_{sid:02d}.log').open('w', encoding='utf-8') as logf:
                res = subprocess.run(cmd, env=env, cwd=str(PKG), stdout=logf, stderr=subprocess.STDOUT)
            if res.returncode != 0:
                failures.append(f'shard_{sid:02d}(gpu={gpu},rc={res.returncode})')
                print(f'[STAGE 0 FAIL] shard_{sid:02d} gpu={gpu} rc={res.returncode}', flush=True)
            else:
                print(f'[STAGE 0 DONE] shard_{sid:02d} ({start}:{end}) gpu={gpu}', flush=True)

    if not work.empty():
        with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
            failures = [f for sub in pool.map(_run_gpu, args.gpus) for f in sub]
        require(not failures, f'Stage 0 GPN-MSA extraction failed shards: {failures}')

    # Merge all verified shards into final cache directory
    gpn_merged = np.empty((TOTAL_ROWS, LENGTH_NT, 768), dtype=np.float32)
    gpn128_merged = np.empty((TOTAL_ROWS, 128, 768), dtype=np.float32)
    covered: List[int] = []
    source_hashes = set()
    for sid, start, end, sdir in shard_specs:
        meta = verify_shard_complete(sdir, start, end, win_sha)
        require(meta is not None, f'missing/invalid GPN shard_{sid:02d}')
        if meta.get('gpn_source_sha256'):
            source_hashes.add(meta['gpn_source_sha256'])
        gpn_merged[start:end] = np.load(sdir / 'gpn.npy', allow_pickle=False)
        gpn128_merged[start:end] = np.load(sdir / 'gpn128.npy', allow_pickle=False)
        covered.extend(range(start, end))

    require(covered == list(range(TOTAL_ROWS)), 'merged GPN rows incomplete or out of order')
    require(bool(np.isfinite(gpn_merged).all()) and bool(np.isfinite(gpn128_merged).all()), 'nonfinite merged GPN values')
    require(float(gpn128_merged.std()) > 0.0, 'degenerate zero-std gpn128')

    out_dir = gpn_cache_dir(args.gpn_feature_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    files_meta: Dict[str, str] = {}
    shapes_meta: Dict[str, List[int]] = {}
    for fname, arr in (('gpn.npy', gpn_merged), ('gpn128.npy', gpn128_merged)):
        fpath = out_dir / fname
        tmp = out_dir / (fname + '.partial.npy')
        np.save(tmp, arr)
        os.replace(tmp, fpath)
        files_meta[fname] = sha(fpath)
        shapes_meta[fname] = list(arr.shape)

    complete_meta = {
        'status': 'complete',
        'protocol': PROTOCOL,
        'feature_protocol': 'unified_symmetric_codon_93_gpn64_v1',
        'gpn_window_offset': 'pos-64',
        'variant_block_index': 63,
        'rows': TOTAL_ROWS,
        'length': LENGTH_NT,
        'windows_sha256': win_sha,
        'fasta_sha256': sha(args.fasta),
        'gpn_source_sha256': sorted(source_hashes)[0] if len(source_hashes) == 1 else sorted(source_hashes),
        'shapes': shapes_meta,
        'files': files_meta,
    }
    write_json(out_dir / 'COMPLETE.json', complete_meta)
    write_json(args.work_dir / 'GPN64_COMPLETE.json', complete_meta)
    print(f'[STAGE 0 COMPLETE] Extracted & verified 4,383 pos-64 GPN-MSA arrays at {out_dir}', flush=True)
    return complete_meta


def print_status(args: argparse.Namespace) -> None:
    meta = verify_gpn_cache_complete(args.gpn_feature_root, args.windows)
    shard_root = args.work_dir / 'shards'
    done = len(list(shard_root.glob('shard_*/DONE.marker'))) if shard_root.is_dir() else 0
    print(f'[STAGE 0 STATUS] shards={done}/{args.num_shards}, cache_complete={meta is not None}, dir={gpn_cache_dir(args.gpn_feature_root)}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument('--windows', type=Path, default=default_windows_path())
        p.add_argument('--fasta', type=Path, default=Path(os.environ.get('STARTGATE_FASTA', 'resources/hg38/hg38.fa')))
        p.add_argument('--msa', type=Path, default=Path(os.environ.get('STARTGATE_MSA', 'resources/GPNMSA/89.zarr.zip')))
        p.add_argument('--gpn-model', type=Path, default=Path(os.environ.get('STARTGATE_GPN_MODEL', 'pretrained/gpn-msa-sapiens')))

    p_run = sub.add_parser('run')
    add_common(p_run)
    p_run.add_argument('--gpus', nargs='+', type=int, default=[1, 3, 0, 2])
    p_run.add_argument('--num-shards', type=int, default=NUM_SHARDS)
    p_run.add_argument('--work-dir', type=Path, required=True)
    p_run.add_argument('--gpn-feature-root', type=Path, default=DEFAULT_GPN_FEATURE_ROOT)

    p_chk = sub.add_parser('check')
    add_common(p_chk)
    p_chk.add_argument('--work-dir', type=Path, required=True)
    p_chk.add_argument('--gpn-feature-root', type=Path, default=DEFAULT_GPN_FEATURE_ROOT)

    p_st = sub.add_parser('status')
    add_common(p_st)
    p_st.add_argument('--num-shards', type=int, default=NUM_SHARDS)
    p_st.add_argument('--work-dir', type=Path, required=True)
    p_st.add_argument('--gpn-feature-root', type=Path, default=DEFAULT_GPN_FEATURE_ROOT)

    p_wk = sub.add_parser('worker')
    add_common(p_wk)
    p_wk.add_argument('--shard-id', type=int, required=True)
    p_wk.add_argument('--start', type=int, required=True)
    p_wk.add_argument('--end', type=int, required=True)
    p_wk.add_argument('--shard-dir', type=Path, required=True)

    args = parser.parse_args()
    if args.action == 'worker':
        run_worker(args)
    elif args.action == 'status':
        print_status(args)
    elif args.action == 'check':
        for req in (args.windows, args.fasta, Path(str(args.fasta) + '.fai'), args.msa, args.gpn_model):
            require(req.exists(), f'Missing Stage 0 path: {req}')
        print('[STAGE 0 CHECK OK]')
    else:
        run_extract_4383(args)


if __name__ == '__main__':
    main()
