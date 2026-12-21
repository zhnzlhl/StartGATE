#!/usr/bin/env bash
set -euo pipefail

ACTION="${1:-run}"
shift || true
if [[ "$ACTION" != "check" && "$ACTION" != "run" && "$ACTION" != "status" ]]; then
  echo "Usage: bash run_StartGATE_pipeline.sh [check|run|status] [extra args e.g. --gpus 0 1 2 3 --retrain-all-10]" >&2
  exit 2
fi

REPO_ROOT="$(cd -- "$(dirname -- "$0")" && pwd)"
PY="${STARTGATE_PYTHON:-python}"
RESULTS="${STARTGATE_RESULTS:-$REPO_ROOT/outputs/startgate_unified93_gpn64}"
GPN_FEATURES="${STARTGATE_GPN_FEATURES:-$REPO_ROOT/features_cache/gpn_pos64}"
BASE_FEATURES="${STARTGATE_BASE_FEATURES:-$REPO_ROOT/features_cache/base_frozen}"
export STARTGATE_DATA_ROOT="${STARTGATE_DATA_ROOT:-$REPO_ROOT/dataset/modeling_4383}"

FASTA="${STARTGATE_FASTA:-$REPO_ROOT/resources/hg38/hg38.fa}"
GTF="${STARTGATE_GTF:-$REPO_ROOT/resources/gencode50/gencode.v50.annotation.gtf.gz}"
MSA="${STARTGATE_MSA:-$REPO_ROOT/resources/GPNMSA/89.zarr.zip}"
GPN_MODEL="${STARTGATE_GPN_MODEL:-$REPO_ROOT/pretrained/gpn-msa-sapiens}"
HYENA_ROOT="${STARTGATE_HYENA_ROOT:-$REPO_ROOT/pretrained/hyena-dna}"
CALM_ROOT="${STARTGATE_CALM_ROOT:-$REPO_ROOT/pretrained/CaLM}"
CALM_WEIGHTS="${STARTGATE_CALM_WEIGHTS:-$REPO_ROOT/pretrained/CaLM/calm_verified_original.ckpt}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CORRECTED13_BASE_FEATURE_ROOT="$BASE_FEATURES"
export CORRECTED13_FEATURE_ROOT="$BASE_FEATURES"
export CORRECTED13_GPN_FEATURE_ROOT="$GPN_FEATURES"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

COMMON_ARGS=(
  --gpus ${STARTGATE_GPUS:-0 1 2 3}
  --results "$RESULTS"
  --gpn-feature-root "$GPN_FEATURES"
  --base-feature-root "$BASE_FEATURES"
  --fasta "$FASTA"
  --gtf "$GTF"
  --msa "$MSA"
  --gpn-model "$GPN_MODEL"
  --hyena-root "$HYENA_ROOT"
  --calm-root "$CALM_ROOT"
  --calm-weights "$CALM_WEIGHTS"
  --min-free-gb 4.5
)

if [[ "$ACTION" != "run" ]]; then
  "$PY" -u -B "$REPO_ROOT/main_train_StartGATE.py" pipeline "$ACTION" "${COMMON_ARGS[@]}" "$@"
  exit 0
fi

"$PY" -u -B "$REPO_ROOT/main_train_StartGATE.py" pipeline check "${COMMON_ARGS[@]}" "$@"
mkdir -p "$RESULTS"
nohup "$PY" -u -B "$REPO_ROOT/main_train_StartGATE.py" pipeline run "${COMMON_ARGS[@]}" "$@" </dev/null >>"$RESULTS/launcher.log" 2>&1 &
echo "PID=$!  mode=$ACTION  log=$RESULTS/launcher.log  results=$RESULTS"
