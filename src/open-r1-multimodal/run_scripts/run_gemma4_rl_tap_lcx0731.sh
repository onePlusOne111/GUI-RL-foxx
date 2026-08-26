#!/bin/bash
set -euo pipefail
# RL Tap-grounding on lcx wrong-dataset (3-screenshot multi-turn text protocol) + bbox annotations.
# Base = SFT checkpoint-264-merged (starbucks-v2-gui-lora-wrong, new system prompt with ## 工具).
# Chat template pinned to /nfs/lcx/foxx/train/models/gemma-4-12B-it/chat_template.jinja (same as SFT deploy).
export CUDA_HOME=/nfs/miniconda3/envs/GUI-G1
export PATH=/nfs/miniconda3/envs/GUI-G1/bin:$PATH
TORCHRUN=/nfs/miniconda3/envs/GUI-G1/bin/torchrun

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MODEL_PATH="${MODEL_PATH:-/nfs/lcx/foxx/train/output/gemma4-12b-starbucks-v2-gui-lora-wrong/v0-20260823-155629/checkpoint-264-merged}"
RUN_NAME="${RUN_NAME:-rl-tap-lcx0731}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6}"
NPROC="$(awk -F',' '{print NF}' <<< "$CUDA_VISIBLE_DEVICES")"

export TOKENIZERS_PARALLELISM=false
export DEBUG_MODE="true"
export LOG_PATH="./debug_log_$RUN_NAME.txt"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
trap '' HUP
export PYTHONPATH="/nfs/wyx/GUI-G1-main/src/open-r1-multimodal/src${PYTHONPATH:+:$PYTHONPATH}"
# 对齐 SFT 推理模板（与 checkpoint 内置 md5 相同，双保险显式 pin）
export CHAT_TEMPLATE_FILE=/nfs/lcx/foxx/train/models/gemma-4-12B-it/chat_template.jinja
# 每条 rollout 打印到 stdout（trajectories_rank*.jsonl 仍存全量）
export ROLLOUT_ECHO="${ROLLOUT_ECHO:-1}"

EVAL_STEPS="${EVAL_STEPS:-30}"
EVAL_DATASET="${EVAL_DATASET:-/nfs/wyx/GUI-G1-main/rl_tap_data/val_rl_tap.jsonl}"

$TORCHRUN --nproc_per_node="$NPROC" \
    --nnodes="1" --node_rank="0" \
    --master_addr="127.0.0.1" --master_port="${MASTER_PORT:-12355}" \
    src/open_r1/grpo_rec.py \
    --deepspeed local_scripts/zero2_lora.json \
    --output_dir "output/$RUN_NAME" \
    --model_name_or_path "$MODEL_PATH" \
    --dataset_name data_config/rl_tap_lcx0731.yaml \
    --image_root /nfs/lcx/foxx/train/dataset \
    --eval_strategy steps --eval_steps "$EVAL_STEPS" \
    --eval_dataset_name "$EVAL_DATASET" \
    --eval_bbox_parquet "" \
    --per_device_eval_batch_size 8 \
    --max_prompt_length 20000 \
    --num_generations 8 \
    --per_device_train_batch_size 8 \
    --gradient_accumulation_steps 6 \
    --logging_steps 1 \
    --bf16 --dtype bfloat16 --data_seed 42 \
    --report_to tensorboard \
    --gradient_checkpointing true \
    --attn_implementation sdpa \
    --num_train_epochs 4 \
    --run_name "$RUN_NAME" \
    --save_steps 52 --save_total_limit 15 --save_only_model true \
    --learning_rate 1e-5 --lr_scheduler_type cosine --warmup_ratio 0.05 \
    --weight_decay 0.1 --adam_beta2 0.95 --optim adamw_torch --max_grad_norm 1.0 \
    --max_completion_length 192 \
    --reward_funcs format point_new2 \
    --monitor_funcs hit distance \
    --temperature 1.0 --top_p 0.95 --beta 0.0 \
    --use_peft true --lora_r 16 --lora_alpha 32 --lora_dropout 0.05
