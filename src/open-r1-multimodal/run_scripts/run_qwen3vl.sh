#!/bin/bash
# GRPO training of Qwen3-VL-8B-Instruct on the open-source GUI-R1-3K grounding data.
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MODEL_PATH="${MODEL_PATH:-/nfs/model/Qwen3-VL-8B-Instruct}"
RUN_NAME="${RUN_NAME:-GUI-G1-Qwen3VL-8B}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
NPROC="$(awk -F',' '{print NF}' <<< "$CUDA_VISIBLE_DEVICES")"

export CUDA_HOME="${CUDA_HOME:-${CONDA_PREFIX:-/usr}}"
export TOKENIZERS_PARALLELISM=false
export DEBUG_MODE="true"
export LOG_PATH="./debug_log_$RUN_NAME.txt"

torchrun --nproc_per_node="$NPROC" \
    --nnodes="1" \
    --node_rank="0" \
    --master_addr="127.0.0.1" \
    --master_port="${MASTER_PORT:-12345}" \
    src/open_r1/grpo_rec.py \
    --deepspeed local_scripts/zero3.json \
    --output_dir "output/$RUN_NAME" \
    --model_name_or_path "$MODEL_PATH" \
    --dataset_name data_config/rec.yaml \
    --image_root data \
    --max_prompt_length 1024 \
    --max_pixels 1003520 \
    --num_generations 8 \
    --per_device_train_batch_size 8 \
    --gradient_accumulation_steps 2 \
    --logging_steps 1 \
    --bf16 \
    --torch_dtype bfloat16 \
    --data_seed 42 \
    --report_to tensorboard \
    --gradient_checkpointing true \
    --attn_implementation sdpa \
    --num_train_epochs 1 \
    --run_name "$RUN_NAME" \
    --save_steps 100 \
    --save_only_model true \
    --learning_rate 1e-6 \
    --max_completion_length 128 \
    --reward_funcs iou hit box \
    --temperature 0.9 \
    --beta 0.0
