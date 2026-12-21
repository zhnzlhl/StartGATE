"""Compute interventional SHAP attributions for frozen unified-93 StartGATE on 877 independent test variants.

Outputs:
  - Panel A (exact 2^5 = 32 coalition Shapley): GPN-MSA, HyenaDNA, CaLM, coevolution edge features, 13-dim annotations
  - Panel B (antithetic permutation interventional SHAP over all 13 active annotations, including r_original_kozak)
"""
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
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import numpy as np

PACKAGE = Path(__file__).resolve().parents[1]
if str(PACKAGE) not in sys.path:
    sys.path.insert(0, str(PACKAGE))

MODALITY_NAMES = ('gpn_msa', 'hyenadna', 'calm', 'coevolution', 'annotation13')
SEED = 20230226
N_BACKGROUND = 64
N_ANTITHETIC_PAIRS = 4  # 8 permutations per background = 512 permutations per sample
SHAP_PROTOCOL = 'corrected13_shap877_unified93_anno93_v1'


def exact_shapley_weights(m: int) -> np.ndarray:
    if m <= 0:
        raise ValueError('m must be positive')
    fact_m = math.factorial(m)
    return np.array([math.factorial(s) * math.factorial(m - s - 1) / fact_m for s in range(m)], dtype=np.float64)


def compute_exact_shapley_from_coalitions(values_2m: np.ndarray, m: int) -> np.ndarray:
    arr = np.asarray(values_2m, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] != (1 << m):
        raise ValueError(f'expected shape [n_bg, {1 << m}], got {arr.shape}')
    weights = exact_shapley_weights(m)
    phi = np.zeros((arr.shape[0], m), dtype=np.float64)
    for j in range(m):
        bit = 1 << j
        for mask in range(1 << m):
            if mask & bit:
                continue
            s = bin(mask).count('1')
            phi[:, j] += weights[s] * (arr[:, mask | bit] - arr[:, mask])
    mean_phi = phi.mean(axis=0)
    expected_diff = float((arr[:, (1 << m) - 1] - arr[:, 0]).mean())
    if not math.isclose(float(mean_phi.sum()), expected_diff, rel_tol=1e-7, abs_tol=1e-8):
        raise AssertionError(f'Shapley additivity failed: sum={mean_phi.sum()} expected={expected_diff}')
    return mean_phi


def build_antithetic_permutations(active_cols: list[int], n_pairs: int, seed: int) -> list[list[int]]:
    if not active_cols:
        return []
    if n_pairs <= 0:
        raise ValueError('n_pairs must be positive')
    rng = np.random.default_rng(seed)
    base = np.asarray(active_cols, dtype=int)
    perms: list[list[int]] = []
    for _ in range(n_pairs):
        fwd = rng.permutation(base).tolist()
        rev = list(reversed(fwd))
        perms.append(fwd)
        perms.append(rev)
    return perms


def aggregate_permutation_shap(
    v_start: float,
    v_end: float,
    interior_scores: np.ndarray,
    perms: list[list[int]],
    n_cols: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not perms:
        z = np.zeros(n_cols, dtype=np.float64)
        return z, z.copy(), z.copy()
    k = len(perms[0])
    p_count = len(perms)
    scores = np.asarray(interior_scores, dtype=np.float64)
    if scores.shape != (p_count, max(k - 1, 0)):
        raise ValueError(f'expected interior_scores shape {(p_count, max(k - 1, 0))}, got {scores.shape}')
    phi_perms = np.zeros((p_count, n_cols), dtype=np.float64)
    for p_idx, perm in enumerate(perms):
        if len(perm) != k:
            raise ValueError('permutation lengths must match')
        if k == 1:
            phi_perms[p_idx, perm[0]] = float(v_end) - float(v_start)
            continue
        prev = float(v_start)
        for step, col in enumerate(perm[:-1]):
            curr = float(scores[p_idx, step])
            phi_perms[p_idx, col] = curr - prev
            prev = curr
        phi_perms[p_idx, perm[-1]] = float(v_end) - prev
        if not math.isclose(float(phi_perms[p_idx].sum()), float(v_end) - float(v_start), rel_tol=1e-7, abs_tol=1e-8):
            raise AssertionError('Permutation telescoping additivity failed')
    half = p_count // 2
    first_half = phi_perms[:half].mean(axis=0) if half > 0 else phi_perms.mean(axis=0)
    second_half = phi_perms[half:].mean(axis=0) if half > 0 else phi_perms.mean(axis=0)
    return phi_perms.mean(axis=0), first_half, second_half


def spearman_corr(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y)
    if int(valid.sum()) < 3:
        return None
    xv = x[valid]
    yv = y[valid]
    if np.std(xv) <= 1e-12 or np.std(yv) <= 1e-12:
        return None

    def _rank(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a, kind='mergesort')
        sorted_a = a[order]
        n = len(sorted_a)
        ranks = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            j = i + 1
            while j < n and sorted_a[j] == sorted_a[i]:
                j += 1
            ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
            i = j
        return ranks

    rx = _rank(xv)
    ry = _rank(yv)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
    if denom <= 1e-12:
        return None
    return float((rx * ry).sum() / denom)


def _check_devices(gpus: list[int]):
    import torch
    import torch_geometric  # noqa: F401
    from src.common import require
    require(
        len(gpus) > 0 and len(gpus) == len(set(gpus)) and all(0 <= g < torch.cuda.device_count() for g in gpus),
        'requested CUDA devices unavailable',
    )


def _load_frozen_startgate(baseline_root: Path):
    from src.common import PROTOCOL, read_json, require
    from src.data_loader import load_data
    from src.nested_cv_evaluator import check_files, group_identity
    from src.ablation_reporter import validate_candidate
    from src.candidate_runner import candidate_items, candidate_signature

    rows, fixed, nested = load_data()
    items = {i['name']: i for i in candidate_items()}
    sg_item = items['startgate']
    sg_dir = baseline_root / 'startgate'
    validate_candidate(sg_dir, 'startgate', 'final')
    expected_id = group_identity(
        'corrected13', 93, rows, fixed, nested,
        candidate_signature(sg_item['name'], sg_item['variant'], sg_item['training_config']),
        sg_item['training_config'], sg_item['variant'], 'final',
    )
    require(expected_id['protocol'] == PROTOCOL and read_json(sg_dir / 'IDENTITY.json') == expected_id, 'final StartGATE identity mismatch')

    refit_dir = sg_dir / 'final' / 'refit'
    require((refit_dir / 'COMPLETE.json').is_file(), 'missing refit COMPLETE.json')
    require((refit_dir / 'model.pt').is_file(), 'missing refit model.pt')
    require((refit_dir / 'normalization.json').is_file(), 'missing refit normalization.json')
    test_dir = sg_dir / 'final' / 'independent_test'
    test_marker = read_json(test_dir / 'COMPLETE.json')
    check_files(test_dir, test_marker['signature'], ['METRICS.json', 'predictions.csv', 'TIME.json'])
    ref_metrics = read_json(test_dir / 'METRICS.json')
    return rows, fixed, nested, sg_item, refit_dir, ref_metrics


def _build_model_and_inputs(rows, sg_item, refit_dir: Path, device):
    import torch
    from src.common import read_json
    from features.feature_cache_loader import check_cache, load_inputs
    from models.StartGATE_training import Model, normalize_training_config, transform_annotation

    _, windows, raw_ann = load_inputs(93, rows, keep_windows=True)
    arrays = check_cache(93)
    norm_state = read_json(refit_dir / 'normalization.json')
    norm_ann = transform_annotation(raw_ann, norm_state['annotation'])
    cfg = normalize_training_config(sg_item['training_config'])
    model = Model(93, True, cfg, sg_item['variant']).to(device)
    model.load_state_dict(torch.load(refit_dir / 'model.pt', map_location=device, weights_only=True))
    model.eval()
    return windows, arrays, raw_ann, norm_ann, norm_state, model


def _sample_template(w):
    order = np.asarray(w['graph_node_window_indices'], dtype=np.int64)
    L = len(order)
    mask = np.asarray(w['graph_node_observed_mask'], dtype=bool)
    cm = np.asarray(w['graph_node_calm_token_indices'], dtype=np.int64) >= 0
    edges = np.asarray(w['edge_index'], dtype=np.int64).reshape(-1, 2).T
    flank = np.asarray(w['edge_flank_nodes'], dtype=np.int64)
    ev = cm[flank] & cm[0]
    signed = np.asarray(w['graph_signed_positions'], dtype=np.int64)
    window_position = order.copy()
    node_role = np.where(signed < 0, 1, np.where(signed > 0, 2, 0)).astype(np.int64)
    ref = np.zeros((L, 4), dtype=np.float32)
    alt = ref.copy()
    ref[0, 'ACGT'.index(w['transcript_ref'])] = 1.0
    alt[0, 'ACGT'.index(w['transcript_alt'])] = 1.0
    sub = np.full(L, -1, dtype=np.int64)
    sub[0] = [(a, b) for a in 'ACGT' for b in 'ACGT' if a != b].index((w['transcript_ref'], w['transcript_alt']))
    return dict(
        order=order, L=L, mask=mask, cm=cm, edges=edges, flank=flank, ev=ev,
        signed=signed, window_position=window_position, node_role=node_role,
        ref=ref, alt=alt, sub=sub, center_mask=(np.arange(L) == 0),
    )


def _extract_sample_modalities(idx: int, w, arrays, norm_ann: np.ndarray, gpn_mean: np.ndarray, gpn_std: np.ndarray):
    order = np.asarray(w['graph_node_window_indices'], dtype=np.int64)
    mask = np.asarray(w['graph_node_observed_mask'], dtype=bool)
    cm = np.asarray(w['graph_node_calm_token_indices'], dtype=np.int64) >= 0
    flank = np.asarray(w['edge_flank_nodes'], dtype=np.int64)

    gpn = ((arrays['gpn'][idx, order] - gpn_mean) / gpn_std).astype(np.float32)
    hyena = np.asarray(arrays['hyena'][idx, order], dtype=np.float32).copy()
    calm = np.asarray(arrays['calm'][idx, order], dtype=np.float32).copy()
    gpn[~mask] = 0.0
    hyena[~mask] = 0.0
    calm[~(mask & cm)] = 0.0
    edge_all_nodes = np.asarray(arrays['coevolution'][idx, order], dtype=np.float32).copy()
    edge_sample = edge_all_nodes[flank]
    return dict(
        gpn=gpn, hyena=hyena, calm=calm,
        edge_all_nodes=edge_all_nodes, edge_sample=edge_sample,
        ann=np.asarray(norm_ann[idx], dtype=np.float32).copy(),
        order=order, mask=mask, cm=cm, flank=flank,
    )


def _eval_perturbed_batches(model, tpl: dict, x_batch: np.ndarray, edge_attr_batch: np.ndarray, ann_batch: np.ndarray, device, batch_size: int = 256) -> np.ndarray:
    import torch
    from torch_geometric.data import Data

    total = ann_batch.shape[0]
    L = tpl['L']
    E = tpl['edges'].shape[1]
    base_edges = torch.from_numpy(tpl['edges']).to(device=device, dtype=torch.long)
    base_role = torch.from_numpy(tpl['node_role']).to(device=device, dtype=torch.long)
    base_signed = torch.from_numpy(tpl['signed']).to(device=device, dtype=torch.long)
    base_winpos = torch.from_numpy(tpl['window_position']).to(device=device, dtype=torch.long)
    base_cm = torch.from_numpy(tpl['cm']).to(device=device, dtype=torch.bool)
    base_mask = torch.from_numpy(tpl['mask']).to(device=device, dtype=torch.bool)
    base_center = torch.from_numpy(tpl['center_mask']).to(device=device, dtype=torch.bool)
    base_ev = torch.from_numpy(tpl['ev']).to(device=device, dtype=torch.bool)
    base_ref = torch.from_numpy(tpl['ref']).to(device=device, dtype=torch.float32)
    base_alt = torch.from_numpy(tpl['alt']).to(device=device, dtype=torch.float32)
    base_sub = torch.from_numpy(tpl['sub']).to(device=device, dtype=torch.long)

    x_single = torch.from_numpy(x_batch[0]).to(device=device, dtype=torch.float32) if x_batch.shape[0] == 1 else None
    ea_single = torch.from_numpy(edge_attr_batch[0]).to(device=device, dtype=torch.float32) if edge_attr_batch.shape[0] == 1 else None

    outputs = np.empty(total, dtype=np.float64)
    with torch.inference_mode():
        for start in range(0, total, batch_size):
            stop = min(start + batch_size, total)
            b = stop - start
            if x_single is not None:
                x_t = x_single.repeat(b, 1)
            else:
                x_t = torch.from_numpy(x_batch[start:stop]).to(device=device, dtype=torch.float32).reshape(b * L, 1792)
            if ea_single is not None:
                ea_t = ea_single.repeat(b, 1)
            else:
                ea_t = torch.from_numpy(edge_attr_batch[start:stop]).to(device=device, dtype=torch.float32).reshape(b * E, 442)
            ann_t = torch.from_numpy(ann_batch[start:stop]).to(device=device, dtype=torch.float32)

            offsets = (torch.arange(b, device=device, dtype=torch.long) * L).view(1, b, 1)
            ei_t = (base_edges.unsqueeze(1) + offsets).reshape(2, b * E)
            batch_vec = torch.arange(b, device=device, dtype=torch.long).repeat_interleave(L)
            data = Data(
                x=x_t, edge_index=ei_t, edge_attr=ea_t, batch=batch_vec, num_nodes=b * L,
                center_mask=base_center.repeat(b), node_role=base_role.repeat(b),
                signed_position=base_signed.repeat(b), window_position=base_winpos.repeat(b),
                calm_mask=base_cm.repeat(b), edge_valid=base_ev.repeat(b),
                ref_one_hot=base_ref.repeat(b, 1), alt_one_hot=base_alt.repeat(b, 1),
                substitution_id=base_sub.repeat(b), observed_mask=base_mask.repeat(b),
                annotation_features=ann_t,
            )
            logits = model(data)
            if not bool(torch.isfinite(logits).all()):
                raise ValueError('Non-finite logits during SHAP perturbation')
            outputs[start:stop] = (logits[:, 1] - logits[:, 0]).detach().cpu().numpy().astype(np.float64)
    return outputs


def _verify_unperturbed_predictions(model, rows, test_indices, windows, arrays, norm_ann, norm_state, ref_metrics, device):
    from src.common import metrics
    from models.StartGATE_training import Graphs, predict

    ds = Graphs(windows, arrays, test_indices, norm_state['gpn'], norm_ann, labels=False)
    probs = predict(model, ds, device, batch_size=64)
    y_true = [int(rows[i]['Label']) for i in test_indices]
    calc = metrics(y_true, probs)
    if abs(calc['AUROC'] - ref_metrics['AUROC']) > 1e-5 or abs(calc['AUPR'] - ref_metrics['AUPR']) > 1e-5:
        raise AssertionError(
            f"Unperturbed holdout mismatch: got AUROC={calc['AUROC']:.6f} AUPR={calc['AUPR']:.6f}, "
            f"expected AUROC={ref_metrics['AUROC']:.6f} AUPR={ref_metrics['AUPR']:.6f}"
        )
    return calc, probs


def _run_worker(args):
    import torch
    from src.common import read_json, require

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    rows, fixed, _, sg_item, refit_dir, _ = _load_frozen_startgate(args.baseline)
    windows, arrays, _, norm_ann, norm_state, model = _build_model_and_inputs(rows, sg_item, refit_dir, device)

    gpn_mean = np.asarray(norm_state['gpn']['mean'], dtype=np.float32)
    gpn_std = np.asarray(norm_state['gpn']['std'], dtype=np.float32)
    active_cols = [idx for idx, flag in enumerate(norm_state['annotation']['active']) if bool(flag)]
    require(len(active_cols) == 13, f'expected all 13 active annotation columns, got {len(active_cols)}')

    meta = read_json(args.results / 'BACKGROUND.json')
    bg_indices = [int(i) for i in meta['background_indices']]
    require(len(bg_indices) == N_BACKGROUND, 'background count mismatch')

    bg_feats = [_extract_sample_modalities(b, windows[b], arrays, norm_ann, gpn_mean, gpn_std) for b in bg_indices]
    bg_gpn = np.stack([f['gpn'] for f in bg_feats], axis=0)
    bg_hyena = np.stack([f['hyena'] for f in bg_feats], axis=0)
    bg_calm = np.stack([f['calm'] for f in bg_feats], axis=0)
    bg_edge_nodes = np.stack([f['edge_all_nodes'] for f in bg_feats], axis=0)
    bg_ann = np.stack([f['ann'] for f in bg_feats], axis=0)

    test_indices = [int(i) for i in fixed['test']]
    assigned = [idx for pos, idx in enumerate(test_indices) if (pos % args.num_workers) == args.worker_id]
    shard_dir = args.results / 'shards'
    shard_dir.mkdir(parents=True, exist_ok=True)

    masks_5 = np.array([[(m >> j) & 1 for j in range(5)] for m in range(32)], dtype=bool)
    perms_per_bg = [
        build_antithetic_permutations(active_cols, N_ANTITHETIC_PAIRS, seed=SEED + 1000 + b_idx)
        for b_idx in range(N_BACKGROUND)
    ]

    for local_pos, idx in enumerate(assigned, 1):
        out_npz = shard_dir / f'sample_{idx:04d}.npz'
        if out_npz.exists() and out_npz.stat().st_size > 0:
            continue

        w = windows[idx]
        tpl = _sample_template(w)
        sf = _extract_sample_modalities(idx, w, arrays, norm_ann, gpn_mean, gpn_std)
        L = tpl['L']
        E = tpl['edges'].shape[1]
        bg_edge_for_sample = bg_edge_nodes[:, tpl['flank'], :]

        # Panel A: Exact 2^5 = 32 Interventional Shapley across 64 backgrounds
        total_a = N_BACKGROUND * 32
        xa = np.empty((total_a, L, 1792), dtype=np.float32)
        eaa = np.empty((total_a, E, 442), dtype=np.float32)
        anna = np.empty((total_a, 13), dtype=np.float32)

        for b_idx in range(N_BACKGROUND):
            sl = slice(b_idx * 32, (b_idx + 1) * 32)
            xa[sl, :, :768] = np.where(masks_5[:, 0][:, None, None], sf['gpn'][None, :, :], bg_gpn[b_idx : b_idx + 1])
            xa[sl, :, 768:1024] = np.where(masks_5[:, 1][:, None, None], sf['hyena'][None, :, :], bg_hyena[b_idx : b_idx + 1])
            xa[sl, :, 1024:1792] = np.where(masks_5[:, 2][:, None, None], sf['calm'][None, :, :], bg_calm[b_idx : b_idx + 1])
            eaa[sl] = np.where(masks_5[:, 3][:, None, None], sf['edge_sample'][None, :, :], bg_edge_for_sample[b_idx : b_idx + 1])
            anna[sl] = np.where(masks_5[:, 4][:, None], sf['ann'][None, :], bg_ann[b_idx : b_idx + 1])

        scores_a = _eval_perturbed_batches(model, tpl, xa, eaa, anna, device, batch_size=args.batch_size).reshape(N_BACKGROUND, 32)
        phi_modalities = compute_exact_shapley_from_coalitions(scores_a, 5)
        v_empty_mod = float(scores_a[:, 0].mean())
        v_full_mod = float(scores_a[:, 31].mean())
        add_err_mod = abs(float(phi_modalities.sum()) - (v_full_mod - v_empty_mod))

        # Panel B: Antithetic Permutation SHAP over all 13 active annotations
        k_act = len(active_cols)  # 13
        n_perms = 2 * N_ANTITHETIC_PAIRS  # 8
        n_inter = k_act - 1  # 12
        total_b = 1 + N_BACKGROUND + N_BACKGROUND * n_perms * n_inter
        ann_b = np.empty((total_b, 13), dtype=np.float32)
        ann_b[0] = sf['ann']
        ann_b[1 : 1 + N_BACKGROUND] = bg_ann

        ptr = 1 + N_BACKGROUND
        for b_idx in range(N_BACKGROUND):
            base_ann = bg_ann[b_idx]
            for perm in perms_per_bg[b_idx]:
                cur = base_ann.copy()
                for col in perm[:-1]:
                    cur[col] = sf['ann'][col]
                    ann_b[ptr] = cur
                    ptr += 1

        xb = np.concatenate([sf['gpn'], sf['hyena'], sf['calm']], axis=-1)[None, :, :]
        eab = sf['edge_sample'][None, :, :]
        scores_b = _eval_perturbed_batches(model, tpl, xb, eab, ann_b, device, batch_size=args.batch_size)

        v_end = float(scores_b[0])
        v_starts = scores_b[1 : 1 + N_BACKGROUND]
        inter_all = scores_b[1 + N_BACKGROUND :].reshape(N_BACKGROUND, n_perms, n_inter)

        phi_bgs = np.empty((N_BACKGROUND, 13), dtype=np.float64)
        half1_bgs = np.empty((N_BACKGROUND, 13), dtype=np.float64)
        half2_bgs = np.empty((N_BACKGROUND, 13), dtype=np.float64)
        for b_idx in range(N_BACKGROUND):
            p_mean, h1, h2 = aggregate_permutation_shap(
                float(v_starts[b_idx]), v_end, inter_all[b_idx], perms_per_bg[b_idx], 13
            )
            phi_bgs[b_idx] = p_mean
            half1_bgs[b_idx] = h1
            half2_bgs[b_idx] = h2

        phi_ann = phi_bgs.mean(axis=0)
        phi_ann_half1 = half1_bgs.mean(axis=0)
        phi_ann_half2 = half2_bgs.mean(axis=0)
        v_empty_ann = float(v_starts.mean())
        add_err_ann = abs(float(phi_ann.sum()) - (v_end - v_empty_ann))

        tmp_npz = shard_dir / f'sample_{idx:04d}.tmp.npz'
        np.savez(
            tmp_npz,
            dataset_row=np.int64(idx),
            phi_modalities=phi_modalities, v_empty_mod=np.float64(v_empty_mod),
            v_full_mod=np.float64(v_full_mod), add_err_mod=np.float64(add_err_mod),
            phi_ann=phi_ann, phi_ann_half1=phi_ann_half1, phi_ann_half2=phi_ann_half2,
            v_empty_ann=np.float64(v_empty_ann), v_end_ann=np.float64(v_end), add_err_ann=np.float64(add_err_ann),
        )
        os.replace(tmp_npz, out_npz)
        if local_pos % 25 == 0 or local_pos == len(assigned):
            print(f'[SHAP WORKER {args.worker_id}] {local_pos}/{len(assigned)} done (row={idx})', flush=True)


def _merge_and_report(args, rows, fixed, norm_state, raw_ann, norm_ann, unperturbed_metrics, unperturbed_probs):
    from src.common import read_json, require, sha, write_json
    from features.feature_cache_loader import COLUMNS

    test_indices = [int(i) for i in fixed['test']]
    shard_dir = args.results / 'shards'
    tables_dir = args.results / 'tables'
    tables_dir.mkdir(parents=True, exist_ok=True)

    mod_rows, ann_rows, val_rows = [], [], []
    phi_mod_mat = np.empty((len(test_indices), 5), dtype=np.float64)
    phi_ann_mat = np.empty((len(test_indices), 13), dtype=np.float64)
    phi_h1_mat = np.empty((len(test_indices), 13), dtype=np.float64)
    phi_h2_mat = np.empty((len(test_indices), 13), dtype=np.float64)
    max_add_mod, max_add_ann = 0.0, 0.0
    v_empty_mod_list, v_full_mod_list, v_empty_ann_list, v_end_ann_list = [], [], [], []

    for pos, (idx, prob) in enumerate(zip(test_indices, unperturbed_probs)):
        npz_path = shard_dir / f'sample_{idx:04d}.npz'
        require(npz_path.is_file(), f'missing sample shard: {npz_path}')
        with np.load(npz_path) as d:
            require(int(d['dataset_row']) == idx, f'row mismatch in {npz_path}')
            pm = np.asarray(d['phi_modalities'], dtype=np.float64)
            pa = np.asarray(d['phi_ann'], dtype=np.float64)
            h1 = np.asarray(d['phi_ann_half1'], dtype=np.float64)
            h2 = np.asarray(d['phi_ann_half2'], dtype=np.float64)
            ve_m, vf_m, ae_m = float(d['v_empty_mod']), float(d['v_full_mod']), float(d['add_err_mod'])
            ve_a, vf_a, ae_a = float(d['v_empty_ann']), float(d['v_end_ann']), float(d['add_err_ann'])

        phi_mod_mat[pos], phi_ann_mat[pos], phi_h1_mat[pos], phi_h2_mat[pos] = pm, pa, h1, h2
        max_add_mod = max(max_add_mod, ae_m)
        max_add_ann = max(max_add_ann, ae_a)
        v_empty_mod_list.append(ve_m)
        v_full_mod_list.append(vf_m)
        v_empty_ann_list.append(ve_a)
        v_end_ann_list.append(vf_a)

        r = rows[idx]
        base_info = {
            'dataset_row': idx, 'variant_id': r['variant_id'],
            'group': int(r['group']), 'Label': int(r['Label']),
            'probability': f'{float(prob):.10f}', 'log_odds': f'{vf_m:.10f}',
        }
        mr = dict(base_info, baseline_log_odds=f'{ve_m:.10f}', additivity_error=f'{ae_m:.3e}')
        for name, val in zip(MODALITY_NAMES, pm):
            mr[name] = f'{val:.10f}'
        mod_rows.append(mr)

        ar = dict(base_info, baseline_log_odds=f'{ve_a:.10f}', additivity_error=f'{ae_a:.3e}')
        for col, val in zip(COLUMNS, pa):
            ar[col] = f'{val:.10f}'
        ann_rows.append(ar)

        vr = {'dataset_row': idx, 'variant_id': r['variant_id'], 'group': int(r['group']), 'Label': int(r['Label'])}
        for col_idx, col in enumerate(COLUMNS):
            rv = float(raw_ann[idx, col_idx])
            nv = float(norm_ann[idx, col_idx])
            vr[f'raw_{col}'] = '' if math.isnan(rv) else f'{rv:.10g}'
            vr[f'norm_{col}'] = f'{nv:.10f}'
        val_rows.append(vr)

    def _write_csv(path: Path, row_dicts: list[dict]):
        tmp = path.with_name(path.name + '.partial')
        with tmp.open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(row_dicts[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(row_dicts)
        os.replace(tmp, path)

    _write_csv(tables_dir / 'shap_modalities_877.csv', mod_rows)
    _write_csv(tables_dir / 'shap_annotations13_877.csv', ann_rows)
    _write_csv(tables_dir / 'annotations13_values_877.csv', val_rows)

    mod_summary = []
    for j, name in enumerate(MODALITY_NAMES):
        vals = phi_mod_mat[:, j]
        mod_summary.append({
            'modality': name,
            'mean_abs_shap': f'{float(np.mean(np.abs(vals))):.10f}',
            'mean_signed_shap': f'{float(np.mean(vals)):.10f}',
            'median_shap': f'{float(np.median(vals)):.10f}',
            'sd_shap': f'{float(np.std(vals, ddof=1)):.10f}',
            'q25_shap': f'{float(np.quantile(vals, 0.25)):.10f}',
            'q75_shap': f'{float(np.quantile(vals, 0.75)):.10f}',
        })
    mod_summary.sort(key=lambda d: float(d['mean_abs_shap']), reverse=True)
    _write_csv(tables_dir / 'summary_modalities.csv', mod_summary)

    raw_test = raw_ann[test_indices]
    norm_test = norm_ann[test_indices]
    active_flags = [bool(x) for x in norm_state['annotation']['active']]
    ann_summary = []
    max_half_diff = 0.0
    for j, col in enumerate(COLUMNS):
        vals = phi_ann_mat[:, j]
        obs = int(np.isfinite(raw_test[:, j]).sum())
        obs_pct = obs / len(test_indices) * 100.0
        sp_raw = spearman_corr(raw_test[:, j], vals)
        sp_norm = spearman_corr(norm_test[:, j], vals)
        half_diff = float(np.max(np.abs(phi_h1_mat[:, j] - phi_h2_mat[:, j])))
        half_mean_abs_diff = abs(float(np.mean(np.abs(phi_h1_mat[:, j]))) - float(np.mean(np.abs(phi_h2_mat[:, j]))))
        max_half_diff = max(max_half_diff, half_mean_abs_diff)
        ann_summary.append({
            'feature': col, 'active': int(active_flags[j]),
            'observed_count_877': obs, 'observed_pct_877': f'{obs_pct:.4f}',
            'mean_abs_shap': f'{float(np.mean(np.abs(vals))):.10f}',
            'mean_signed_shap': f'{float(np.mean(vals)):.10f}',
            'median_shap': f'{float(np.median(vals)):.10f}',
            'sd_shap': f'{float(np.std(vals, ddof=1)):.10f}',
            'spearman_raw_vs_shap': '' if sp_raw is None else f'{sp_raw:.6f}',
            'spearman_norm_vs_shap': '' if sp_norm is None else f'{sp_norm:.6f}',
            'half_split_mean_abs_diff': f'{half_mean_abs_diff:.10f}',
            'half_split_max_sample_diff': f'{half_diff:.10f}',
        })
    ann_summary.sort(key=lambda d: (int(d['active']), float(d['mean_abs_shap'])), reverse=True)
    _write_csv(tables_dir / 'summary_annotations13.csv', ann_summary)

    corr_ab = spearman_corr(phi_mod_mat[:, 4], phi_ann_mat.sum(axis=1))
    bg_meta = read_json(args.results / 'BACKGROUND.json')
    summary_payload = {
        'protocol': SHAP_PROTOCOL,
        'n_test': len(test_indices),
        'n_background': N_BACKGROUND,
        'background_seed': SEED,
        'background_indices': bg_meta['background_indices'],
        'output_space': 'binary_log_odds (logit_pos - logit_neg)',
        'panel_a_method': 'exact_2_to_5_coalition_interventional_shap',
        'panel_b_method': f'antithetic_permutation_interventional_shap ({N_ANTITHETIC_PAIRS} pairs = {2 * N_ANTITHETIC_PAIRS} perms/bg, fixed sample sequence/edge)',
        'active_annotation_count': sum(active_flags),
        'inactive_annotations': [c for c, f in zip(COLUMNS, active_flags) if not f],
        'unperturbed_holdout_check': unperturbed_metrics,
        'max_additivity_error_panel_a': max_add_mod,
        'max_additivity_error_panel_b': max_add_ann,
        'mean_baseline_log_odds_panel_a': float(np.mean(v_empty_mod_list)),
        'mean_full_log_odds_panel_a': float(np.mean(v_full_mod_list)),
        'mean_baseline_log_odds_panel_b': float(np.mean(v_empty_ann_list)),
        'mean_full_log_odds_panel_b': float(np.mean(v_end_ann_list)),
        'max_half_split_mean_abs_diff_panel_b': max_half_diff,
        'spearman_panel_a_anno13_vs_panel_b_sum': corr_ab,
    }
    write_json(args.results / 'SUMMARY.json', summary_payload)
    files_to_hash = {f'tables/{p.name}': sha(p) for p in sorted(tables_dir.glob('*.csv'))}
    files_to_hash['SUMMARY.json'] = sha(args.results / 'SUMMARY.json')
    files_to_hash['BACKGROUND.json'] = sha(args.results / 'BACKGROUND.json')
    write_json(args.results / 'COMPLETE.json', {
        'status': 'complete', 'protocol': SHAP_PROTOCOL,
        'n_test': len(test_indices), 'n_background': N_BACKGROUND,
        'active_annotation_count': sum(active_flags), 'files': files_to_hash,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('check', 'run', 'worker', 'report'))
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--gpus', nargs='+', type=int, default=[1, 3, 0, 2])
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--worker-id', type=int, default=0)
    parser.add_argument('--num-workers', type=int, default=1)
    args = parser.parse_args()

    if args.action == 'worker':
        _run_worker(args)
        return

    import torch
    from src.common import read_json, require, write_json
    from features.feature_cache_loader import check_cache, check_inputs

    rows, fixed, _, sg_item, refit_dir, ref_metrics = _load_frozen_startgate(args.baseline)
    print(f"[CHECK] Frozen StartGATE n=877 ref AUROC={ref_metrics['AUROC']:.9f} AUPR={ref_metrics['AUPR']:.9f}", flush=True)

    if args.action == 'check':
        _check_devices(args.gpus)
        check_inputs(93, rows)
        check_cache(93)
        device = torch.device(f'cuda:{args.gpus[0]}' if torch.cuda.is_available() else 'cpu')
        windows, arrays, _, norm_ann, norm_state, model = _build_model_and_inputs(rows, sg_item, refit_dir, device)
        require(sum(bool(x) for x in norm_state['annotation']['active']) == 13, 'expected 13 active annotations')
        _verify_unperturbed_predictions(model, rows, fixed['test'], windows, arrays, norm_ann, norm_state, ref_metrics, device)
        print('[CHECK] CUDA, PyG, frozen 93 bp cache, 13/13 active annotations & unperturbed 877 verified.', flush=True)
        return

    args.results.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    device = torch.device(f'cuda:{args.gpus[0]}' if torch.cuda.is_available() else 'cpu')
    windows, arrays, raw_ann, norm_ann, norm_state, model = _build_model_and_inputs(rows, sg_item, refit_dir, device)
    require(sum(bool(x) for x in norm_state['annotation']['active']) == 13, 'expected 13 active annotations')
    unperturbed_metrics, unperturbed_probs = _verify_unperturbed_predictions(
        model, rows, fixed['test'], windows, arrays, norm_ann, norm_state, ref_metrics, device,
    )

    if args.action == 'run':
        import fcntl  # Linux server only.
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        with (args.results / '.run.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                sys.exit('Another SHAP runner is already active in this directory.')
            _check_devices(args.gpus)
            rng = np.random.default_rng(SEED)
            bg_indices = sorted(int(x) for x in rng.choice(np.asarray(fixed['train'], dtype=int), size=N_BACKGROUND, replace=False))
            bg_path = args.results / 'BACKGROUND.json'
            if bg_path.is_file():
                existing_bg = read_json(bg_path)
                require(existing_bg.get('background_indices') == bg_indices, 'existing BACKGROUND.json mismatch')
            else:
                write_json(bg_path, {'seed': SEED, 'n_background': N_BACKGROUND, 'background_indices': bg_indices})
            logs_dir = args.results / 'logs'
            logs_dir.mkdir(parents=True, exist_ok=True)
            num_workers = len(args.gpus)

            def _launch(worker_idx: int, gpu: int):
                env = os.environ.copy()
                env.update(
                    CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER='PCI_BUS_ID',
                    OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
                )
                cmd = [
                    sys.executable, '-u', '-B', str(Path(__file__).resolve()), 'worker',
                    '--results', str(args.results), '--baseline', str(args.baseline),
                    '--batch-size', str(args.batch_size),
                    '--worker-id', str(worker_idx), '--num-workers', str(num_workers),
                ]
                print(f'[SHAP START] worker={worker_idx}/{num_workers} gpu={gpu}', flush=True)
                with (logs_dir / f'worker_{worker_idx}_gpu{gpu}.log').open('a', encoding='utf-8') as log:
                    res = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
                print(f'[SHAP DONE] worker={worker_idx} gpu={gpu} exit={res.returncode}', flush=True)
                return res.returncode

            with ThreadPoolExecutor(max_workers=num_workers) as pool:
                codes = list(pool.map(lambda pair: _launch(*pair), enumerate(args.gpus)))
            require(all(c == 0 for c in codes), f'worker failure exit codes: {codes}')

    _merge_and_report(args, rows, fixed, norm_state, raw_ann, norm_ann, unperturbed_metrics, unperturbed_probs)
    print(f'[SHAP COMPLETE] {args.results / "tables"} in {time.perf_counter() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
