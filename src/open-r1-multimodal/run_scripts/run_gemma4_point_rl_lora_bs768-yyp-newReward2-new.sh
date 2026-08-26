#!/bin/bash
set -euo pipefail
# Cursor Debug (attach rank0 only):
#   CUDA_VISIBLE_DEVICES=2 CURSOR_DEBUG=1 MASTER_PORT=12355 bash "$0"
# then F5 → "Attach: GRPO rank0" in launch.json
# Use GUI-G1 env directly (avoid conda activate's set -u + NVCC_PREPEND_FLAGS conflict)
export CUDA_HOME=/nfs/miniconda3/envs/GUI-G1
export PATH=/nfs/miniconda3/envs/GUI-G1/bin:$PATH
TORCHRUN=/nfs/miniconda3/envs/GUI-G1/bin/torchrun

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MODEL_PATH="${MODEL_PATH:-/nfs/yuanxinting/output/starbucks_text_stage2/from_grounding_ckpt400/stage1_merged}"
RUN_NAME="${RUN_NAME:-gemma4-point-rl-lora-10k-bs768-rewardNew2_0817-v3}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5}"
NPROC="$(awk -F',' '{print NF}' <<< "$CUDA_VISIBLE_DEVICES")"

export CUDA_HOME="${CUDA_HOME:-${CONDA_PREFIX:-/usr}}"
export TOKENIZERS_PARALLELISM=false
export DEBUG_MODE="true"
export LOG_PATH="./debug_log_$RUN_NAME.txt"
# Avoid CUDA allocator fragmentation so reserved memory does not keep climbing.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# Ignore SIGHUP: Cursor/SSH hangup previously killed torchrun after a few hours.
trap '' HUP
# point import at the wyx copy of the code (do not touch the shared env editable install)
export PYTHONPATH="/nfs/wyx/GUI-G1-main/src/open-r1-multimodal/src${PYTHONPATH:+:$PYTHONPATH}"
# Local debugpy for Cursor attach (not installed into the shared GUI-G1 env)
export CURSOR_DEBUGPY_PATH="${CURSOR_DEBUGPY_PATH:-/nfs/wyx/GUI-G1-main/.debugpy}"

EVAL_STEPS="${EVAL_STEPS:-30}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-20}"
EVAL_DATASET="${EVAL_DATASET:-/nfs/wyx/GUI-G1-main/scripts/yyp_scripts/datas/mobile_gemma4_v2_text_bbox_test_800.jsonl}"
EVAL_MAX_SAMPLES="${EVAL_MAX_SAMPLES:-}"
# Train/eval share the 800 test jsonl so monitor/hit_reward and eval/click_acc
# are on the same data. Remaining gap is T=1.0 sampling vs greedy.
# Real 10k RL: DATASET_NAME=data_config/mobile_gemma4_point_bbox_10k.yaml
DATASET_NAME="${DATASET_NAME:-data_config/mobile_gemma4_point_bbox_10k.yaml}"
# EVAL_STEPS=1 is for bringing the eval loop up. 800-sample greedy eval every
# step is slow; raise EVAL_STEPS (e.g. 52, aligned with save_steps) afterwards.

$TORCHRUN --nproc_per_node="$NPROC" \
    --nnodes="1" \
    --node_rank="0" \
    --master_addr="127.0.0.1" \
    --master_port="${MASTER_PORT:-12355}" \
    src/open_r1/grpo_rec.py \
    --deepspeed local_scripts/zero2_lora.json \
    --output_dir "output/$RUN_NAME" \
    --model_name_or_path "$MODEL_PATH" \
    --dataset_name "$DATASET_NAME" \
    --image_root /nfs/yuanxinting/data/MolmoPoint-GUISyn/mobile_gemma4_v2_text \
    --eval_strategy steps \
    --eval_steps "$EVAL_STEPS" \
    --eval_dataset_name "$EVAL_DATASET" \
    --per_device_eval_batch_size "$EVAL_BATCH_SIZE" \
    ${EVAL_MAX_SAMPLES:+--eval_max_samples "$EVAL_MAX_SAMPLES"} \
    --max_prompt_length 20000 \
    --num_generations 16 \
    --per_device_train_batch_size 8 \
    --gradient_accumulation_steps 16 \
    --logging_steps 1 \
    --bf16 \
    --dtype bfloat16 \
    --data_seed 44 \
    --report_to tensorboard \
    --gradient_checkpointing true \
    --attn_implementation sdpa \
    --num_train_epochs 8 \
    --run_name "$RUN_NAME" \
    --save_steps 104 \
    --save_total_limit 15 \
    --save_only_model true \
    --learning_rate 1e-5 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.05 \
    --weight_decay 0.1 \
    --adam_beta2 0.95 \
    --optim adamw_torch \
    --max_grad_norm 1.0 \
    --max_completion_length 80 \
    --reward_funcs format point_new2 \
    --monitor_funcs hit distance \
    --temperature 1.0 \
    --top_p 0.95 \
    --beta 0.0 \
    --use_peft true \
    --lora_r 16 \
    --lora_alpha 32 \
    --lora_dropout 0.05 
    # ${RESUME_FROM:+--resume_from_checkpoint "$RESUME_FROM"}
