"""Frozen candidate matrix for the 93 bp plus 48 nt corrected13 study."""

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from copy import deepcopy


CANDIDATE_NAMES = (
    'startgate',
    'input_no_annotation13',
    'input_no_gpn_msa',
    'input_no_hyenadna',
    'input_no_calm',
    'input_no_three_features',
    'structure_shuffle_edge_attr',
    'structure_shuffle_position',
    'structure_no_edge_attr_star',
    'structure_no_edge_attr_chain',
)

BASE_TRAINING_CONFIG = {
    'model': {
        'hidden_dim': 128,
        'num_layers': 2,
        'heads': 4,
        'dropout': 0.5,
        'conditioner_hidden_dim': 64,
        'conditioner_dropout': 0.5,
        'use_mutation_identity': False,
        'use_dynamic_attention': False,
        'asymmetric': False,
        'multipath_readout': False,
    },
    'optimizer': {'learning_rate': 1e-4, 'weight_decay': 5e-4},
    'training': {
        'batch_size': 32,
        'label_smoothing': 0.1,
        'gradient_clip_norm': 1.0,
        'max_rounds': 100,
        'patience': 15,
    },
}

_BASE = {
    'annotation_mode': 'conditioned13',
    'feature_mask': (True, True, True),
    'topology': 'frozen',
    'use_edge_features': True,
    'shuffle_edge_attributes': False,
    'shuffle_positions': False,
    'perturbation_seed': 20230226,
}

_VARIANTS = {
    'startgate': {},
    'input_no_annotation13': {'annotation_mode': 'off'},
    'input_no_gpn_msa': {'feature_mask': (False, True, True)},
    'input_no_hyenadna': {'feature_mask': (True, False, True)},
    'input_no_calm': {'feature_mask': (True, True, False)},
    'input_no_three_features': {'feature_mask': (False, False, False)},
    'structure_shuffle_edge_attr': {'shuffle_edge_attributes': True},
    'structure_shuffle_position': {'shuffle_positions': True},
    'structure_no_edge_attr_star': {'topology': 'star_no_edge_attr', 'use_edge_features': False},
    'structure_no_edge_attr_chain': {'topology': 'chain_no_edge_attr', 'use_edge_features': False},
}


def candidate_config(name):
    if name not in _VARIANTS:
        raise KeyError('unknown candidate: ' + str(name))
    config = deepcopy(_BASE)
    config.update(_VARIANTS[name])
    config['name'] = name
    return config


def candidate_items():
    return [candidate_config(name) for name in CANDIDATE_NAMES]
