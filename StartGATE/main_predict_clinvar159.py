"""Top-level CLI entrypoint for frozen StartGATE inference & temporal cohort evaluation on ClinVar159."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run StartGATE inference and rule validation on the temporal ClinVar159 external cohort (Figure 3)."
    )
    sub = parser.add_subparsers(dest="task", required=True)
    sub.add_parser("inference", help="Run frozen StartGATE inference from pre-extracted ClinVar159 features.")
    sub.add_parser("full-rules", help="End-to-end ClinVar159 windows, 4-modality features, inference, and 41,871-sub rule scan.")
    args, remainder = parser.parse_known_args()

    sys.argv = [f"main_predict_clinvar159.py {args.task}", *remainder]
    if args.task == "inference":
        from src.clinvar159_inference import main as fn
    else:
        from src.clinvar159_rules_runner import main as fn
    fn()


if __name__ == "__main__":
    main()
