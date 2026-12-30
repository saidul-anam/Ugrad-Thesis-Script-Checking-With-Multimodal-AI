#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

PY=./script_checking/bin/python
export PYTHONPATH=.
export PYTHONUNBUFFERED=1

MODEL_DIR="${MODEL_DIR:-/mnt/models/google/gemma-4-31B-it-qat-w4a16-ct}"
CHAT_TEMPLATE="${CHAT_TEMPLATE:-/mnt/models/hf/hub/models--google--gemma-4-31B-it-qat-w4a16-ct/snapshots/52f3f65bc7a02d555763bc923bd1d9094898219d/chat_template.jinja}"
VLLM_PORT="${VLLM_PORT:-8020}"
API_BASE="http://localhost:${VLLM_PORT}"
API_URL="${API_BASE}/v1"

OUT_EXTRACT="outputs_2/extracted/english"
OUT_EVAL="outputs_2/final/pipeline/english"
OUT_REPEAT="outputs_2/final/repeat/english"
OUT_MONO="outputs_2/final/monolithic/english"
OUT_SCORES="outputs_2/final/scores"
OUT_LABELS="outputs_2/labels/arbitration_labels.csv"
LOG="outputs_2/run_full.log"
VLLM_LOG="outputs_2/vllm_server.log"

mkdir -p "$OUT_EXTRACT" "$OUT_EVAL" "$OUT_REPEAT" "$OUT_SCORES" "$(dirname "$OUT_LABELS")"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

VLLM_PID=""
STARTED_VLLM=0
cleanup() {
  if [ "$STARTED_VLLM" = "1" ] && [ -n "$VLLM_PID" ] && kill -0 "$VLLM_PID" 2>/dev/null; then
    log "=== Stopping vLLM server (PID $VLLM_PID) ==="
    kill -TERM -- "-$VLLM_PID" 2>/dev/null || kill -TERM "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

# Verify local model & template exist (prevents any unexpected HF download)
if [ ! -d "$MODEL_DIR" ]; then
  log "ERROR: Local model directory not found: $MODEL_DIR"
  exit 1
fi
if [ ! -f "$CHAT_TEMPLATE" ]; then
  log "ERROR: Chat template not found: $CHAT_TEMPLATE"
  exit 1
fi

log "=== GPU check ==="
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader | tee -a "$LOG"

if curl -sf "${API_BASE}/health" >/dev/null 2>&1; then
  log "=== Reusing running vLLM server at ${API_URL} ==="
else
  GPU_USED_MIB="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d '[:space:]')"
  if [ "${FORCE_GPU:-0}" != "1" ] && [ -n "$GPU_USED_MIB" ] && [ "$GPU_USED_MIB" -gt 4000 ]; then
    log "ERROR: GPU currently has ${GPU_USED_MIB} MiB VRAM in use. Wait until free (or rerun with FORCE_GPU=1)."
    exit 1
  fi

  log "=== Starting vLLM server (${MODEL_DIR}) on port ${VLLM_PORT} ==="
  VLLM_USE_FLASHINFER_SAMPLER=0 MODEL="$MODEL_DIR" TEMPLATE="$CHAT_TEMPLATE" PORT="$VLLM_PORT" \
    setsid scripts/serve_vllm.sh > "$VLLM_LOG" 2>&1 &
  VLLM_PID=$!
  STARTED_VLLM=1

  READY=0
  for i in $(seq 1 100); do
    if curl -sf "${API_BASE}/health" >/dev/null 2>&1; then
      READY=1
      log "vLLM server READY after $((i*3))s"
      break
    fi
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
      log "ERROR: vLLM server exited early. Last 40 lines of $VLLM_LOG:"
      tail -n 40 "$VLLM_LOG" | tee -a "$LOG"
      exit 1
    fi
    sleep 3
  done
  if [ "$READY" != "1" ]; then
    log "ERROR: Timed out waiting for vLLM server at ${API_BASE}/health"
    tail -n 40 "$VLLM_LOG" | tee -a "$LOG"
    exit 1
  fi
fi

# format: "<raw_pdf_folder>:<canonical_paper_id>:<output_folder>"
PAPERS=(
  "SE_06_Q1:SE_06_Q1:se_06_q1"
  "SE_07_Q1:SE_07_Q1:se_07_q1"
  "SE_08_Q1:SE_08_Q1:se_08_q1"
  "se_10_q1:SE_10_Q1:se_10_q1"
)

# 1. Fresh extraction (Stages 0–3b) for all 4 papers (resumable with --skip-extracted)
for spec in "${PAPERS[@]}"; do
  IFS=: read -r in_dir paper_id out_dir <<< "$spec"
  log "=== Extract $paper_id ($in_dir -> $OUT_EXTRACT/$out_dir) via vLLM ==="
  "$PY" scripts/extract_scripts.py --lang english \
    --pdf-dir "data/raw_pdfs/english/$in_dir" \
    --output-dir "$OUT_EXTRACT/$out_dir" \
    --api --api-url "$API_URL" \
    --skip-extracted --non-interactive 2>&1 | tee -a "$LOG"
done

# 2. Fresh Stage 4 modular evaluation per paper (resumable with --skip-evaluated)
for spec in "${PAPERS[@]}"; do
  IFS=: read -r _ paper_id out_dir <<< "$spec"
  log "=== Evaluate (modular) $paper_id via vLLM ==="
  "$PY" scripts/evaluate_scripts.py --lang english \
    --paper "$paper_id" \
    --extraction-dir "$OUT_EXTRACT/$out_dir" \
    --output-dir "$OUT_EVAL/$out_dir" \
    --eval-mode modular \
    --api --api-url "$API_URL" \
    --skip-evaluated --non-interactive 2>&1 | tee -a "$LOG"
done

# Optional: set RUN_MONOLITHIC=1 to also run the monolithic ablation
if [ "${RUN_MONOLITHIC:-0}" = "1" ]; then
  mkdir -p "$OUT_MONO"
  for spec in "${PAPERS[@]}"; do
    IFS=: read -r _ paper_id out_dir <<< "$spec"
    log "=== Evaluate (monolithic) $paper_id via vLLM ==="
    "$PY" scripts/evaluate_scripts.py --lang english \
      --paper "$paper_id" \
      --extraction-dir "$OUT_EXTRACT/$out_dir" \
      --output-dir "$OUT_MONO/$out_dir" \
      --eval-mode monolithic \
      --api --api-url "$API_URL" \
      --skip-evaluated --non-interactive 2>&1 | tee -a "$LOG"
  done
fi

# 3. Greedy repeatability check (10 Class-10 scripts)
log "=== Repeatability check (SE_10_Q1 top 10) via vLLM ==="
"$PY" scripts/evaluate_scripts.py --lang english \
  --paper SE_10_Q1 \
  --extraction-dir "$OUT_EXTRACT/se_10_q1" \
  --output-dir "$OUT_REPEAT/se_10_q1" \
  --top 10 --eval-mode modular \
  --api --api-url "$API_URL" \
  --skip-evaluated --non-interactive 2>&1 | tee -a "$LOG"

# Stop vLLM before CPU-only checks to free GPU right away
cleanup
STARTED_VLLM=0

# 4. Build / merge Stage 3b candidate labeling sheet across all 4 classes
log "=== Build Stage 3b labeling sheet ==="
"$PY" scripts/label_arbitration_candidates.py \
  --lang english --extracted-dir "$OUT_EXTRACT" \
  --out "$OUT_LABELS" --per-script 20 2>&1 | tee -a "$LOG"

# 5. CPU verification & dev benchmark (run --split test once manually after reviewing dev)
log "=== CPU checks ==="
"$PY" scripts/lint_rubrics.py 2>&1 | tee -a "$LOG"
"$PY" scripts/evaluate_transcription.py \
  --lang english --extracted-dir "$OUT_EXTRACT" 2>&1 | tee -a "$LOG"
"$PY" scripts/benchmark_evaluation.py \
  --eval-dir "$OUT_EVAL" \
  --split dev --out-dir "$OUT_SCORES" --tag v2_dev 2>&1 | tee -a "$LOG"

log "=== DONE ==="
