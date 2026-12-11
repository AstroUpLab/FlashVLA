#!/usr/bin/env bash
set -euo pipefail

# End-to-end small-scale Event-VLA validation experiment
# Runs inside the RoboDojo conda environment on a single RTX 4090 GPU.

PYTHON_BIN="${PYTHON_BIN:-python}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET_DIR="${ROOT_DIR}/data/dynamic_grasp_v1"

echo "=== [Step 1] Collect 300 synchronized RGB + Event expert episodes ==="
${PYTHON_BIN} "${ROOT_DIR}/src/data/collect_dataset.py" \
  --out-dir "${DATASET_DIR}" \
  --num-episodes 300 \
  --tiers L1_slow_clean L2_fast_blur L3_accel_dark

for MODE in rgb_only rgb_history event_only rgb_event_vlm rgb_event_expert; do
  echo "=== [Step 2] Train mode=${MODE} ==="
  ${PYTHON_BIN} "${ROOT_DIR}/scripts/train_vla.py" \
    --dataset-dir "${DATASET_DIR}" \
    --mode "${MODE}" \
    --out-dir "${ROOT_DIR}/outputs/train/${MODE}" \
    --epochs 25 \
    --batch-size 64

  echo "=== [Step 3] Closed-loop evaluation mode=${MODE} ==="
  ${PYTHON_BIN} "${ROOT_DIR}/src/eval/evaluate_closed_loop.py" \
    --ckpt "${ROOT_DIR}/outputs/train/${MODE}/best.pt" \
    --episodes-per-tier 20 \
    --replan-steps 4 \
    --out-json "${ROOT_DIR}/outputs/eval/${MODE}.json"
done

echo "=== [Bonus] Async Dual-Frequency Evaluation (VLM every 4 replans) ==="
${PYTHON_BIN} "${ROOT_DIR}/src/eval/evaluate_closed_loop.py" \
  --ckpt "${ROOT_DIR}/outputs/train/rgb_event_expert/best.pt" \
  --episodes-per-tier 20 \
  --replan-steps 4 \
  --vlm-cache-interval 4 \
  --out-json "${ROOT_DIR}/outputs/eval/rgb_event_expert_async4.json"
