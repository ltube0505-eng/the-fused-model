#!/bin/bash
cd /root/autodl-tmp/MHA2MLA

BASE=/root/autodl-tmp/models/SmolLM/MHA2MLA

models=(
  "SmolLM-135M-MLA-dkv8"
  "SmolLM-135M-MLA-dkv16"
  "SmolLM-135M-MLA-dkv32"
  "SmolLM-135M-GQA-dkv128"
  "SmolLM-360M-MLA-dkv8"
  "SmolLM-360M-MLA-dkv16"
  "SmolLM-360M-MLA-dkv32"
  "SmolLM-360M-GQA-dkv128"
)

for name in "${models[@]}"; do
  MODEL_PATH=$BASE/$name
  OUT_DIR=./eval_results/$name

  echo ""
  echo "==================================================="
  echo ">>> lighteval 评测 $name"
  echo "==================================================="

  if [ ! -d "$MODEL_PATH" ]; then
    echo "❌ 模型不存在: $MODEL_PATH,跳过"
    continue
  fi

  accelerate launch --num_processes=1 \
      ./eval/eval.py \
      accelerate \
      --model_args "pretrained=${MODEL_PATH},revision=main,dtype=bfloat16,max_length=2048" \
      --override_batch_size 16 \
      --custom_tasks "./eval/tasks.py" \
      --tasks "./eval/smollm1_base.txt" \
      --output_dir "${OUT_DIR}"

  echo "[$name] ✅ 评测完成"
done

echo ""
echo "🎉 全部 8 个模型 lighteval 评测完毕"