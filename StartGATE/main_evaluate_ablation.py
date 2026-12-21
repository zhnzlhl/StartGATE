"""Top-level CLI entrypoint for StartGATE independent test (n=877) ablation & public-tool comparisons."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate StartGATE input/correction ablations (Tables 6-7) and paired comparisons against 14 public tools (Figure 2)."
    )
    sub = parser.add_subparsers(dest="task", required=True)
    sub.add_parser("ablation", help="Run 877 holdout ablation and correction controls (Tables 6 & 7).")
    sub.add_parser("compare-public", help="Run gene-disjoint paired evaluation against 14 public pathogenicity predictors.")
    sub.add_parser("summary", help="Summarize 10-candidate nested CV or final results.")
    args, remainder = parser.parse_known_args()

    sys.argv = [f"main_evaluate_ablation.py {args.task}", *remainder]
    if args.task == "ablation":
        from src.holdout877_ablation import main as fn
    elif args.task == "compare-public":
        from src.public_tool_comparison import main as fn
    else:
        from src.ablation_reporter import main as fn
    fn()


if __name__ == "__main__":
    main()
