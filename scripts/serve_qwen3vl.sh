#!/bin/bash
# Serve Qwen3-VL-32B-Instruct on a single GPU for EgoMind labeling.
# Do not start this while the 2-GPU Qwen3-32B server is occupying both cards
# unless you pick a free device, e.g. GPU=1.
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/mnt/data_oss/models/Qwen3-VL-32B-Instruct}"
SERVED_NAME="${SERVED_NAME:-Qwen3-VL-32B-Instruct}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8090}"
GPU="${GPU:-0}"
LOG_FILE="${LOG_FILE:-/root/egomind/logs/qwen3vl_labeler.log}"
VENV_DIR="${VENV_DIR:-/root/venvs/vllm}"
PYTHON_BIN="${PYTHON_BIN:-${VENV_DIR}/bin/python}"
MAX_LEN="${MAX_LEN:-8192}"
GPU_UTIL="${GPU_UTIL:-0.88}"

if [ ! -x "${PYTHON_BIN}" ]; then
    echo "vLLM venv missing. Run: bash /root/setup_vllm_env.sh"
    exit 1
fi
if [ ! -d "${MODEL_PATH}" ]; then
    echo "model not found: ${MODEL_PATH}"
    exit 1
fi

mkdir -p "$(dirname "${LOG_FILE}")"
export CUDA_VISIBLE_DEVICES="${GPU}"

echo "Starting ${SERVED_NAME} on GPU ${GPU}  port ${PORT}"
echo "Log: ${LOG_FILE}"

nohup "${PYTHON_BIN}" -m vllm.entrypoints.openai.api_server \
    --model "${MODEL_PATH}" \
    --served-model-name "${SERVED_NAME}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization "${GPU_UTIL}" \
    --max-model-len "${MAX_LEN}" \
    --limit-mm-per-prompt '{"image":8,"video":1}' \
    --allowed-local-media-path /mnt/data_oss \
    --enforce-eager \
    --trust-remote-code \
    > "${LOG_FILE}" 2>&1 &

echo "PID=$!"
echo "API: http://${HOST}:${PORT}/v1/chat/completions"
echo "Then: export EGOMIND_VLM_BASE_URL=http://127.0.0.1:${PORT}/v1"
echo "      python scripts/mine_scene_candidates.py --vlm --limit 50"
echo "Check: tail -f ${LOG_FILE}"
