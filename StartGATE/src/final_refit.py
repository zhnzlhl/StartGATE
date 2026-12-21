"""Run the final refit and one independent-test confirmation for one candidate."""

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import argparse
from pathlib import Path

from src.common import require
from models.experiment_config import CANDIDATE_NAMES
from src.candidate_runner import run_candidates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidate', required=True, choices=CANDIDATE_NAMES)
    parser.add_argument('--results', type=Path, required=True)
    args = parser.parse_args()
    require(args.candidate in CANDIDATE_NAMES, 'unknown candidate')
    run_candidates(args.results, [args.candidate], scope='final')


if __name__ == '__main__':
    main()
