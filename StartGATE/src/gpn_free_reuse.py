"""Verified exact-invariant reuse helper for GPN-MSA-free configurations
(`input_no_gpn_msa` and `input_no_three_features`).

In Model.forward & MutationCentricGAT.forward, whenever `feature_mask[0] == False`,
the GPN-MSA slice (`x[:, :768]`) is multiplied/replaced by zero and skipped in modality
encoding. Thus training curves, validation AUPR, weights, and predictions are
mathematically bit-for-bit independent of `gpn.npy` / `gpn128.npy`.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

PKG = Path(__file__).resolve().parents[1]
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from src.common import METRICS, PROTOCOL, metrics as compute_metrics, read_json, require, sha, table, write_json
from features.feature_cache_loader import build_combined_graph_features_manifest
from src.data_loader import load_data
from src.nested_cv_evaluator import check_files, fingerprint, group_identity
from src.candidate_runner import candidate_items, candidate_signature

GPN_FREE_CANDIDATES = ('input_no_gpn_msa', 'input_no_three_features')
OLD_PROTOCOL = 'full4383_disjoint_unified93_anno93_v1'
DEFAULT_REUSE_FROM: Optional[Path] = None


def _is_gpn_free(name: str, variant_config: Dict[str, Any]) -> bool:
    mask = variant_config.get('feature_mask', (True, True, True))
    return name in GPN_FREE_CANDIDATES and len(mask) == 3 and not bool(mask[0])


def _item_map() -> Dict[str, Dict[str, Any]]:
    return {item['name']: item for item in candidate_items()}


def _new_identity(item: Dict[str, Any], rows: List[Dict[str, Any]], fixed: Dict[str, Any], nested: Dict[str, Any], scope: str) -> Dict[str, Any]:
    cfg = item['training_config']
    variant = item['variant']
    sig = candidate_signature(item['name'], variant, cfg)
    return group_identity('corrected13', 93, rows, fixed, nested, sig, cfg, variant, scope)


def _check_old_identity(old_id: Dict[str, Any], new_id: Dict[str, Any], name: str, scope: str) -> None:
    require(old_id.get('protocol') == OLD_PROTOCOL, f'{name} source protocol != {OLD_PROTOCOL}: {old_id.get("protocol")}')
    require(old_id.get('scope') == scope, f'{name} source scope != {scope}')
    require(old_id.get('variant_config') == new_id.get('variant_config'), f'{name} variant_config mismatch')
    require(old_id.get('training_config') == new_id.get('training_config'), f'{name} training_config mismatch')
    require(old_id.get('split_sha256') == new_id.get('split_sha256'), f'{name} split_sha256 mismatch')
    require(old_id.get('rows_sha256') == new_id.get('rows_sha256'), f'{name} rows_sha256 mismatch')


def reuse_development_gpn_free(old_results_root: Path, new_dev_dir: Path) -> List[str]:
    """Verify & copy `input_no_gpn_msa` and `input_no_three_features` into `new_dev_dir`."""
    old_dev = Path(old_results_root) / 'development'
    if not old_dev.is_dir():
        return []
    rows, fixed, nested = load_data()
    items = _item_map()
    reused: List[str] = []

    for name in GPN_FREE_CANDIDATES:
        src = old_dev / name
        dst = new_dev_dir / name
        if (dst / 'COMPLETE.json').is_file():
            try:
                cur_id = read_json(dst / 'IDENTITY.json')
                if cur_id.get('protocol') == PROTOCOL:
                    reused.append(name)
                    continue
            except Exception:
                pass
        if not ((src / 'COMPLETE.json').is_file() and (src / 'IDENTITY.json').is_file() and (src / 'SUMMARY.json').is_file()):
            continue

        item = items[name]
        require(_is_gpn_free(name, item['variant']), f'{name} is not GPN-free!')
        old_id = read_json(src / 'IDENTITY.json')
        new_id = _new_identity(item, rows, fixed, nested, 'development')
        _check_old_identity(old_id, new_id, name, 'development')

        # Validate source integrity
        old_comp = read_json(src / 'COMPLETE.json')
        require(old_comp.get('protocol') == OLD_PROTOCOL, f'source COMPLETE protocol mismatch for {name}')
        for fn, fh in old_comp.get('files', {}).items():
            fp = src / fn
            require(fp.is_file() and sha(fp) == fh, f'corrupt source file {fp}')
        oof_src = src / 'OOF'
        require((oof_src / 'COMPLETE.json').is_file() and (oof_src / 'predictions.csv').is_file(), f'missing OOF in {src}')
        oof_comp = read_json(oof_src / 'COMPLETE.json')
        require(oof_comp.get('protocol') == OLD_PROTOCOL, f'OOF protocol mismatch in {src}')
        for fn, fh in oof_comp.get('files', {}).items():
            fp = oof_src / fn
            require(fp.is_file() and sha(fp) == fh, f'corrupt OOF file {fp}')

        # Copy to destination & re-seal under current PROTOCOL
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True, exist_ok=True)
        for fn in ('SUMMARY.json', 'metrics_summary.csv', 'outer_folds.csv', 'unit_timings.csv', 'CORRECTED_INPUTS.json', 'VARIANT_CONFIG.json'):
            if (src / fn).is_file():
                shutil.copy2(src / fn, dst / fn)

        # Update SUMMARY identity fields inside SUMMARY.json
        summary = read_json(src / 'SUMMARY.json')
        summary['protocol'] = PROTOCOL
        summary['identity_sha256'] = fingerprint(new_id)
        summary['reused_gpn_free_from'] = str(src)
        write_json(dst / 'SUMMARY.json', summary)

        oof_dst = dst / 'OOF'
        oof_dst.mkdir(parents=True, exist_ok=True)
        for fn in ('predictions.csv', 'METRICS.json', 'TIME.json'):
            if (oof_src / fn).is_file():
                shutil.copy2(oof_src / fn, oof_dst / fn)
        oof_sig = str(old_comp.get('signature', old_id.get('signature')))
        write_json(
            oof_dst / 'COMPLETE.json',
            {
                'protocol': PROTOCOL,
                'signature': new_id['signature'],
                'files': {fn: sha(oof_dst / fn) for fn in ('METRICS.json', 'predictions.csv', 'TIME.json') if (oof_dst / fn).is_file()},
            },
        )

        write_json(dst / 'IDENTITY.json', new_id)
        write_json(dst / 'GRAPH_FEATURES.json', build_combined_graph_features_manifest())
        write_json(
            dst / 'REUSED_GPN_INVARIANT.json',
            {
                'candidate': name,
                'stage': 'development',
                'invariant_reason': 'feature_mask[0] == False zeros gpn[:768] in Model.forward and skips modality_encoders[0]',
                'source_dir': str(src),
                'source_protocol': OLD_PROTOCOL,
                'source_complete_sha256': sha(src / 'COMPLETE.json'),
                'source_oof_predictions_sha256': sha(oof_src / 'predictions.csv'),
            },
        )
        group_files = ('SUMMARY.json', 'unit_timings.csv', 'metrics_summary.csv', 'outer_folds.csv', 'CORRECTED_INPUTS.json', 'VARIANT_CONFIG.json', 'GRAPH_FEATURES.json')
        write_json(
            dst / 'COMPLETE.json',
            {
                'protocol': PROTOCOL,
                'signature': new_id['signature'],
                'files': {fn: sha(dst / fn) for fn in group_files if (dst / fn).is_file()},
            },
        )
        reused.append(name)
        print(f'[DEV REUSE GPN-FREE] Verified & copied {name} from {src}', flush=True)
    return reused


def reuse_holdout877_gpn_free(old_results_root: Path, new_holdout_dir: Path) -> List[str]:
    """Verify & copy 877 holdout refit results for GPN-free controls."""
    old_holdout = Path(old_results_root) / 'holdout877'
    if not old_holdout.is_dir():
        return []
    rows, fixed, nested = load_data()
    items = _item_map()
    reused: List[str] = []

    for name in GPN_FREE_CANDIDATES:
        src = old_holdout / name
        dst = new_holdout_dir / name
        if (dst / 'HOLDOUT_COMPLETE.json').is_file() and (dst / 'final' / 'independent_test' / 'COMPLETE.json').is_file():
            try:
                cur_hc = read_json(dst / 'HOLDOUT_COMPLETE.json')
                if cur_hc.get('protocol') == PROTOCOL:
                    reused.append(name)
                    continue
            except Exception:
                pass
        ind_src = src / 'final' / 'independent_test'
        if not ((src / 'IDENTITY.json').is_file() and (src / 'HOLDOUT_COMPLETE.json').is_file() and (ind_src / 'COMPLETE.json').is_file()):
            continue

        item = items[name]
        require(_is_gpn_free(name, item['variant']), f'{name} is not GPN-free!')
        old_id = read_json(src / 'IDENTITY.json')
        new_id = _new_identity(item, rows, fixed, nested, 'final')
        _check_old_identity(old_id, new_id, name, 'final')

        old_hc = read_json(src / 'HOLDOUT_COMPLETE.json')
        require(old_hc.get('protocol') == OLD_PROTOCOL and old_hc.get('name') == name, f'holdout marker mismatch for {name}')
        old_ind_comp = read_json(ind_src / 'COMPLETE.json')
        require(old_ind_comp.get('protocol') == OLD_PROTOCOL, f'ind test protocol mismatch for {name}')
        for fn, fh in old_ind_comp.get('files', {}).items():
            fp = ind_src / fn
            require(fp.is_file() and sha(fp) == fh, f'corrupt source holdout file {fp}')

        # Verify 877 row identity & metrics
        records = table(ind_src / 'predictions.csv', ',')
        require(len(records) == 877, f'expected 877 predictions in {ind_src}')
        for rec, row_idx in zip(records, fixed['test']):
            r0 = rows[row_idx]
            require(all(rec[k] == str(r0[k]) for k in ('dataset_row', 'variant_id', 'Label', 'group')), f'row mismatch in {ind_src}')
        comp_scores = compute_metrics([int(r['Label']) for r in records], [float(r['probability']) for r in records])
        saved_scores = read_json(ind_src / 'METRICS.json')
        require(all(math.isclose(v, saved_scores[k], rel_tol=1e-10, abs_tol=1e-12) for k, v in comp_scores.items()), f'metrics mismatch in {ind_src}')

        # Copy to destination & re-seal under PROTOCOL
        if dst.exists():
            shutil.rmtree(dst)
        ind_dst = dst / 'final' / 'independent_test'
        ind_dst.mkdir(parents=True, exist_ok=True)
        for fn in ('METRICS.json', 'predictions.csv', 'TIME.json'):
            if (ind_src / fn).is_file():
                shutil.copy2(ind_src / fn, ind_dst / fn)
        write_json(
            ind_dst / 'COMPLETE.json',
            {
                'protocol': PROTOCOL,
                'signature': new_id['signature'],
                'files': {fn: sha(ind_dst / fn) for fn in ('METRICS.json', 'predictions.csv', 'TIME.json') if (ind_dst / fn).is_file()},
            },
        )
        write_json(dst / 'IDENTITY.json', new_id)
        write_json(dst / 'GRAPH_FEATURES.json', build_combined_graph_features_manifest())
        write_json(
            dst / 'REUSED_GPN_INVARIANT.json',
            {
                'candidate': name,
                'stage': 'holdout877',
                'invariant_reason': 'feature_mask[0] == False zeros gpn[:768] in Model.forward and skips modality_encoders[0]',
                'source_dir': str(src),
                'source_protocol': OLD_PROTOCOL,
                'source_predictions_sha256': sha(ind_src / 'predictions.csv'),
            },
        )
        new_units = dict(old_hc.get('unit_marker_sha256', {}))
        new_units['final/independent_test'] = sha(ind_dst / 'COMPLETE.json')
        write_json(
            dst / 'HOLDOUT_COMPLETE.json',
            {
                'name': name,
                'protocol': PROTOCOL,
                'scope': 'fixed_holdout_followup',
                'fits': int(old_hc.get('fits', 6)),
                'n': 877,
                'identity_sha256': fingerprint(new_id),
                'refit_rounds': int(old_hc['refit_rounds']),
                'unit_marker_sha256': new_units,
                'reused_gpn_free': True,
            },
        )
        reused.append(name)
        print(f'[HOLDOUT REUSE GPN-FREE] Verified & copied {name} from {src}', flush=True)
    return reused
