"""Top-level CLI entrypoint for StartGATE unified 93 bp feature & 13D annotation preparation."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="StartGATE feature extraction: unified 93 bp windows, 13D transcript annotations, GPN-MSA (pos-64), HyenaDNA, CaLM, and MSA coevolution."
    )
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("windows", help="Build unified 93 bp (45 + ATG + 45) spliced transcript windows (-- --help for options).")
    sub.add_parser("annotations", help="Build 13-dim transcript-level regulatory annotations (13/13 active).")
    sub.add_parser("gpn-msa", help="Extract pos-64 128 bp GPN-MSA embeddings across multi-GPU shards.")
    sub.add_parser("clinvar-features", help="Extract all 4 modalities (GPN-MSA, HyenaDNA, CaLM, Coevolution) on cohort windows.")
    args, remainder = parser.parse_known_args()

    sys.argv = [f"main_feature_prepare.py {args.stage}", *remainder]
    if args.stage == "windows":
        from features.window_93bp_prepare import main as fn
    elif args.stage == "annotations":
        from features.transcript_annotation_13d import main as fn
    elif args.stage == "gpn-msa":
        from features.GPN_MSA_feature_prepare import main as fn
    else:
        from features.sequence_coevolution_prepare import main as fn
    fn()


if __name__ == "__main__":
    main()
