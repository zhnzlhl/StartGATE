"""GPU VRAM probing, 4-GPU feasibility check, and adaptive GPU selection."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import argparse
import json
import os
import subprocess
from typing import Any, Dict, List, Optional, Sequence


DEFAULT_MIN_FREE_GB = 4.5
DEFAULT_PREFERRED_ORDER = (1, 3, 0, 2)


def query_gpus_nvidia_smi() -> List[Dict[str, Any]]:
    """Query physical GPUs in PCI_BUS_ID order via nvidia-smi."""
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        gpus: List[Dict[str, Any]] = []
        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 5:
                continue
            gpus.append(
                {
                    "index": int(parts[0]),
                    "name": parts[1],
                    "total_mb": int(float(parts[2])),
                    "used_mb": int(float(parts[3])),
                    "free_mb": int(float(parts[4])),
                }
            )
        if gpus:
            return gpus
    except Exception:
        pass

    # Fallback to PyTorch CUDA runtime if nvidia-smi is unavailable.
    try:
        import torch

        gpus = []
        for idx in range(torch.cuda.device_count()):
            free_b, total_b = torch.cuda.mem_get_info(idx)
            total_mb = int(total_b // (1024 * 1024))
            free_mb = int(free_b // (1024 * 1024))
            gpus.append(
                {
                    "index": int(idx),
                    "name": str(torch.cuda.get_device_name(idx)),
                    "total_mb": total_mb,
                    "used_mb": max(0, total_mb - free_mb),
                    "free_mb": free_mb,
                }
            )
        return gpus
    except Exception:
        return []


def select_gpus(
    requested: Optional[Sequence[int]] = None,
    min_free_gb: float = DEFAULT_MIN_FREE_GB,
    preferred_order: Sequence[int] = DEFAULT_PREFERRED_ORDER,
    strict: bool = False,
    gpu_inventory: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Select eligible GPUs with >= min_free_gb free VRAM and assess 4-GPU feasibility."""
    inventory = list(gpu_inventory) if gpu_inventory is not None else query_gpus_nvidia_smi()
    min_free_mb = int(round(float(min_free_gb) * 1024.0))
    by_idx: Dict[int, Dict[str, Any]] = {int(g["index"]): dict(g) for g in inventory}

    if requested is None:
        order: List[int] = [int(g) for g in preferred_order if int(g) in by_idx]
        for idx in sorted(by_idx):
            if idx not in order:
                order.append(idx)
        mode = "auto"
    else:
        seen = set()
        order = []
        for g in requested:
            idx = int(g)
            if idx not in seen:
                seen.add(idx)
                order.append(idx)
        mode = "explicit"

    eligible: List[int] = []
    skipped: List[Dict[str, Any]] = []
    statuses: Dict[int, str] = {}

    for idx in order:
        info = by_idx.get(idx)
        if info is None:
            reason = "gpu_index_not_found"
            if strict:
                raise RuntimeError(f"Requested GPU {idx} not found (detected={sorted(by_idx)})")
            skipped.append({"index": idx, "reason": reason, "free_mb": 0})
            continue
        free_mb = int(info["free_mb"])
        if free_mb >= min_free_mb:
            eligible.append(idx)
            statuses[idx] = "ELIGIBLE"
        else:
            reason = f"insufficient_free_vram ({free_mb} MiB < {min_free_mb} MiB)"
            statuses[idx] = f"SKIPPED ({free_mb} MiB free < {min_free_mb} MiB)"
            if strict:
                raise RuntimeError(f"Requested GPU {idx} {reason}")
            skipped.append({"index": idx, "name": info.get("name", ""), "free_mb": free_mb, "reason": reason})

    rows: List[Dict[str, Any]] = []
    for idx in sorted(by_idx):
        item = dict(by_idx[idx])
        item["status"] = statuses.get(idx, "NOT_REQUESTED")
        rows.append(item)

    result = {
        "mode": mode,
        "min_free_gb": float(min_free_gb),
        "min_free_mb": min_free_mb,
        "detected_count": len(inventory),
        "requested_gpus": list(order) if requested is not None else None,
        "eligible_gpus": eligible,
        "skipped_gpus": skipped,
        "four_gpu_feasible": bool(len(inventory) >= 4 and len(eligible) >= 4),
        "inventory": rows,
    }
    if not eligible:
        raise RuntimeError(
            "No eligible GPUs available with >= %.2f GB free VRAM.\n%s"
            % (float(min_free_gb), format_gpu_report(result))
        )
    return result


def format_gpu_report(selection: Dict[str, Any]) -> str:
    """Format a human-readable GPU inventory and 4-GPU feasibility summary."""
    lines = [
        f"GPU Plan (mode={selection['mode']}, min_free={selection['min_free_gb']:.2f} GB / {selection['min_free_mb']} MiB):",
        "  ID | Name | Total(MiB) | Used(MiB) | Free(MiB) | Status",
    ]
    for g in selection.get("inventory", []):
        lines.append(
            f"  {g['index']}  | {g.get('name', 'unknown')} | {g.get('total_mb', 0)} | "
            f"{g.get('used_mb', 0)} | {g.get('free_mb', 0)} | {g.get('status', '')}"
        )
    feasible_str = "YES (4-GPU parallel ready)" if selection["four_gpu_feasible"] else f"NO (running with {len(selection['eligible_gpus'])} GPUs)"
    lines.append(f"  4-GPU Feasible: {feasible_str}")
    lines.append(f"  Eligible GPUs : {selection['eligible_gpus']}")
    if selection.get("skipped_gpus"):
        lines.append(f"  Skipped GPUs  : {[s['index'] for s in selection['skipped_gpus']]}")
    return "\n".join(lines)


def parse_gpu_tokens(tokens: Optional[Sequence[str]]) -> Optional[List[int]]:
    """Parse ['auto'] -> None, or list of integer GPU indices."""
    if not tokens:
        return None
    if len(tokens) == 1 and str(tokens[0]).strip().lower() == "auto":
        return None
    return [int(t) for t in tokens]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", nargs="+", default=["auto"], help="'auto' or space-separated GPU indices")
    parser.add_argument("--min-free-gb", type=float, default=DEFAULT_MIN_FREE_GB)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    sel = select_gpus(
        requested=parse_gpu_tokens(args.gpus),
        min_free_gb=args.min_free_gb,
        strict=args.strict,
    )
    if args.json:
        print(json.dumps(sel, indent=2, ensure_ascii=False))
    else:
        print(format_gpu_report(sel))


if __name__ == "__main__":
    main()
