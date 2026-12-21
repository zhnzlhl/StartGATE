"""Top-level CLI entrypoint for saturated single-base substitution scanning & sensitive-position rules (Figures 6-8)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run saturated single-base substitution scanning (877 test: 228,801 subs; ClinVar159: 41,871 subs) and gene-disjoint rule generalization."
    )
    sub = parser.add_subparsers(dest="task", required=True)
    sub.add_parser("scan877", help="Run multi-GPU single-base scan across all 877 independent test variants.")
    sub.add_parser("analyze877", help="Merge shards and evaluate 526-group sensitive-position rules on 877 test.")
    sub.add_parser("clinvar159", help="Run ClinVar159 single-base substitution scan & 80/79 rule generalization.")
    args, remainder = parser.parse_known_args()

    sys.argv = [f"main_scan_single_base.py {args.task}", *remainder]
    if args.task == "scan877":
        from src.scan877_orchestrator import main as fn
    elif args.task == "analyze877":
        from src.scan877_analyzer import main as fn
    else:
        from src.clinvar159_rules_runner import main as fn
    fn()


if __name__ == "__main__":
    main()
