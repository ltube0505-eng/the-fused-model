#!/bin/bash
set -u

cd /root/autodl-tmp/MHA2MLA

export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_ENABLE_HF_TRANSFER=0

BASE=/root/autodl-tmp/models/SmolLM/MHA2MLA
LOG_DIR=/root/autodl-tmp/MHA2MLA/eval_logs
mkdir -p "$LOG_DIR"

MODELS=(
    "SmolLM-135M-MLA-dkv8"
    "SmolLM-135M-MLA-dkv16"
    "SmolLM-135M-MLA-dkv32"
    "SmolLM-360M-MLA-dkv8"
    "SmolLM-360M-MLA-dkv16"
    "SmolLM-360M-MLA-dkv32"
)

for name in "${MODELS[@]}"; do
    MODEL_PATH="$BASE/$name"
    OUT_DIR="./eval_results/${name}_FINAL"
    LOG_FILE="$LOG_DIR/${name}.log"

    if [ ! -d "$MODEL_PATH" ]; then
        echo "[SKIP] $name: directory not found"
        continue
    fi
    if [ ! -f "$MODEL_PATH/model.safetensors" ]; then
        echo "[SKIP] $name: model.safetensors not found"
        continue
    fi

    echo ""
    echo "=========================================="
    echo "[$(date '+%H:%M:%S')] Evaluating: $name"
    echo "  log -> $LOG_FILE"
    echo "  out -> $OUT_DIR"
    echo "=========================================="

    accelerate launch --num_processes=1 \
        ./eval/eval.py \
        accelerate \
        --model_args "pretrained=${MODEL_PATH},revision=main,dtype=bfloat16,max_length=2048" \
        --override_batch_size 16 \
        --custom_tasks "./eval/tasks.py" \
        --tasks "./eval/smollm1_base.txt" \
        --output_dir "$OUT_DIR" \
        > "$LOG_FILE" 2>&1

    rc=$?
    if [ $rc -eq 0 ]; then
        echo "[$(date '+%H:%M:%S')] DONE: $name"
        # 提取结果表格末段
        echo "--- Results ---"
        grep -A 20 "^|.*Task.*|" "$LOG_FILE" | head -25
    else
        echo "[$(date '+%H:%M:%S')] FAILED: $name (exit=$rc)"
        echo "--- Last 30 lines of log ---"
        tail -30 "$LOG_FILE"
    fi
done

echo ""
echo "=========================================="
echo "All done. Logs in $LOG_DIR"
echo "Results in ./eval_results/*_FINAL"
echo "=========================================="
