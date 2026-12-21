"""Top-level CLI entrypoint for two-level interventional SHAP attribution on StartGATE (Figure 5)."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> None:
    from src.shap877_attribution import main as shap_main
    shap_main()


if __name__ == "__main__":
    main()
