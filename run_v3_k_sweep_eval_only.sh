#!/bin/bash
# Evaluate trained v3 checkpoints on a denser Rician K sweep without retraining.
# Use this after run_clean_rician_k.sh or an equivalent training run has produced ckpts.

set -euo pipefail

DATASET=${DATASET:-cifar10}
IMAGE_SIZE=${IMAGE_SIZE:-32}
RATIO=${RATIO:-0.1667}
BUDGET=${BUDGET:-1.0}
CHANNEL=${CHANNEL:-Rician}
read -r -a SNR_LIST <<< "${SNR_LIST:-"-10 -7 -4 -1 1 4 7 10 13"}"
# Dense K list emphasizes the transition region before los_rel saturates.
read -r -a EVAL_K_LIST <<< "${EVAL_K_LIST:-"0 0.25 0.5 1 2 4 10"}"
BATCH_SIZE=${BATCH_SIZE:-128}
NUM_WORKERS=${NUM_WORKERS:-2}
OUT_ROOT=${OUT_ROOT:-exp_clean_rician_k}
SIM_ROOT=${SIM_ROOT:-paper_sims_v3_k_sweep}
CANONICAL_DIR=${CANONICAL_DIR:-canonical_v3_k_sweep}
KSWEEP_DIR=${KSWEEP_DIR:-k_sweep_tables_v3}
EVAL_MODES=${EVAL_MODES:-baseline,linear,importance_only,channel_only,snr_only,full}
read -r -a SELECTED_SNRS <<< "${SELECTED_SNRS:-"-7 1 10"}"

BASE_CKPT=${BASE_CKPT:-$OUT_ROOT/ckpts_baseline_${CHANNEL}/baseline_best.pth}
MAP_JSON=${MAP_JSON:-$OUT_ROOT/fis_ckpt_map.json}

if [ ! -f "$BASE_CKPT" ]; then
  echo "Missing baseline checkpoint: $BASE_CKPT" >&2
  echo "Run run_clean_rician_k.sh first, or set BASE_CKPT=/path/to/baseline_best.pth" >&2
  exit 1
fi
if [ ! -f "$MAP_JSON" ]; then
  echo "Missing FIS checkpoint map: $MAP_JSON" >&2
  echo "Run run_clean_rician_k.sh first, or set MAP_JSON=/path/to/fis_ckpt_map.json" >&2
  exit 1
fi

rm -rf "$SIM_ROOT" "$CANONICAL_DIR" "$KSWEEP_DIR"
mkdir -p "$SIM_ROOT"

JSON_LIST=()
for K in "${EVAL_K_LIST[@]}"; do
  SAVE_DIR="$SIM_ROOT/K_${K}"
  echo "[K-sweep] Evaluating K=$K -> $SAVE_DIR"
  python run_paper_sims.py \
    --baseline_ckpt "$BASE_CKPT" \
    --fis_ckpt_map_json "$MAP_JSON" \
    --channel "$CHANNEL" --rician_k "$K" \
    --ratio "$RATIO" --budget "$BUDGET" \
    --snrs "${SNR_LIST[@]}" \
    --modes "$EVAL_MODES" \
    --dataset "$DATASET" --image_size "$IMAGE_SIZE" \
    --batch_size "$BATCH_SIZE" --num_workers "$NUM_WORKERS" \
    --save_dir "$SAVE_DIR"
  JSON_LIST+=("$SAVE_DIR/paper_sims_results.json")
done

python make_canonical_tables.py --json "${JSON_LIST[@]}" --output_dir "$CANONICAL_DIR"
python make_k_sweep_tables.py \
  --input_csv "$CANONICAL_DIR/canonical_results.csv" \
  --output_dir "$KSWEEP_DIR" \
  --selected_snrs "${SELECTED_SNRS[@]}" \
  --method full

echo "Done. Use:"
echo "  $CANONICAL_DIR/canonical_results.csv"
echo "  $KSWEEP_DIR/table_k_descriptor_map.tex"
echo "  $KSWEEP_DIR/table_full_gain_vs_k.tex"
echo "  $KSWEEP_DIR/k_sweep_report.txt"
