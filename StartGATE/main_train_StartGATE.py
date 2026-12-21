"""Top-level CLI entrypoint for StartGATE environment checks, 5x5 nested CV, final refit, and full pipeline."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and validate StartGATE (5x5 gene-disjoint nested CV, full-dev refit, or end-to-end 6-stage pipeline)."
    )
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("check", help="Validate unified 93 bp inputs, annotations, caches, and unit tests.")
    sub.add_parser("cv", help="Run 5x5 gene-disjoint nested cross-validation across StartGATE & ablation configs.")
    sub.add_parser("refit", help="Run final development-set refit and independent-test evaluation.")
    sub.add_parser("pipeline", help="Run the full 6-stage 4-GPU pipeline (GPN-MSA extract -> CV -> refit -> ablation -> SHAP -> ClinVar159 -> 877 scan).")
    args, remainder = parser.parse_known_args()

    sys.argv = [f"main_train_StartGATE.py {args.mode}", *remainder]
    if args.mode == "check":
        from src.environment_check import main as fn
    elif args.mode == "cv":
        from src.multi_gpu_trainer import main as fn
    elif args.mode == "refit":
        from src.final_refit import main as fn
    else:
        from src.pipeline_orchestrator import main as fn
    fn()


if __name__ == "__main__":
    main()
