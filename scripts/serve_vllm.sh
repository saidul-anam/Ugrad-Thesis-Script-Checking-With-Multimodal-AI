#!/bin/bash
# ==============================================================================
# Serve Gemma 4 31B IT through vLLM for the pipeline's API engine
#   (extract_scripts.py / evaluate_scripts.py --api --api-url http://localhost:8020/v1,
#    bench_pages.py --api-url http://localhost:8020/v1)
#
# The server takes most of the GPU (about 30 GB at the default 0.90), so it cannot run next to a
# pipeline job that loads the model itself, or next to anyone else's large GPU job. Start it in tmux:
#   tmux new -d -s vllm scripts/serve_vllm.sh
#   curl -s localhost:8020/health && echo up          # ready once this answers (loading takes a few minutes)
#   tmux kill-session -t vllm                         # stop
#
# The checkpoint is Google's QAT w4a16 model, not the bf16 weights that GemmaCudaEngine quantizes to 4 bit
# with bitsandbytes, so transcription CER must be measured again before it replaces the local engine.
# The chat template is the bf16 snapshot's (2026-07-09) that GemmaCudaEngine uses; the QAT folder ships
# an older one. generation_config.json stays on (--generation-config auto) for its end-of-turn token ids.
# ==============================================================================

VLLM_BIN="${VLLM_BIN:-/home/ubuntu/venvs/vllm/bin/vllm}"
MODEL="${MODEL:-/mnt/models/google/gemma-4-31B-it-qat-w4a16-ct}"
SERVED_NAME="${SERVED_NAME:-gemma-4-31b-it-qat}"
PORT="${PORT:-8020}"
GPU_UTIL="${GPU_UTIL:-0.90}"
MAX_LEN="${MAX_LEN:-16384}"
TEMPLATE="${TEMPLATE:-$(ls /mnt/models/hf/hub/models--google--gemma-4-31b-it/snapshots/*/chat_template.jinja | head -1)}"

export HF_HOME="${HF_HOME:-/mnt/models/hf}"

exec "$VLLM_BIN" serve "$MODEL" \
    --served-model-name "$SERVED_NAME" \
    --port "$PORT" \
    --max-model-len "$MAX_LEN" \
    --gpu-memory-utilization "$GPU_UTIL" \
    --limit-mm-per-prompt '{"image": 1}' \
    --chat-template "$TEMPLATE"
