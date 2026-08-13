#!/bin/bash
# GRPO RL (LoRA) of the Gemma4 grounding checkpoint on MolmoPoint point+bbox data.
# Base = merged 400-step SFT model; a fresh LoRA adapter (r16/a32) is trained on top.
# Reward: format(0.1) + point(0.9, SE-GUI point-vs-box: inside-box + quadratic decay).
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MODEL_PATH="${MODEL_PATH:-/nfs/yuanxinting/output/starbucks_text_stage2/from_grounding_ckpt400/stage1_merged}"
RUN_NAME="${RUN_NAME:-gemma4-point-rl-lora-10k}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3,4,5,6}"
NPROC="$(awk -F',' '{print NF}' <<< "$CUDA_VISIBLE_DEVICES")"

export CUDA_HOME="${CUDA_HOME:-${CONDA_PREFIX:-/usr}}"
export TOKENIZERS_PARALLELISM=false
export DEBUG_MODE="true"
export LOG_PATH="./debug_log_$RUN_NAME.txt"
# point import at the wyx copy of the code (do not touch the shared env editable install)
export PYTHONPATH="/nfs/wyx/GUI-G1-main/src/open-r1-multimodal/src${PYTHONPATH:+:$PYTHONPATH}"

torchrun --nproc_per_node="$NPROC" \
    --nnodes="1" \
    --node_rank="0" \
    --master_addr="127.0.0.1" \
    --master_port="${MASTER_PORT:-12355}" \
    src/open_r1/grpo_rec.py \
    --deepspeed local_scripts/zero2_lora.json \
    --output_dir "output/$RUN_NAME" \
    --model_name_or_path "$MODEL_PATH" \
    --dataset_name data_config/mobile_gemma4_point_bbox_10k.yaml \
    --image_root /nfs/yuanxinting/data/MolmoPoint-GUISyn/mobile_gemma4_v2_text \
    --max_prompt_length 20000 \
    --num_generations 8 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --logging_steps 1 \
    --bf16 \
    --dtype bfloat16 \
    --data_seed 42 \
    --report_to tensorboard \
    --gradient_checkpointing true \
    --attn_implementation sdpa \
    --num_train_epochs 1 \
    --run_name "$RUN_NAME" \
    --save_steps 200 \
    --save_total_limit 3 \
    --save_only_model true \
    --learning_rate 1e-5 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.05 \
    --weight_decay 0.1 \
    --adam_beta2 0.95 \
    --optim adamw_torch \
    --max_grad_norm 1.0 \
    --max_completion_length 64 \
    --reward_funcs format point \
    --temperature 1.2 \
    --beta 0.0 \
    --use_peft true \
    --lora_r 16 \
    --lora_alpha 32 \
    --lora_dropout 0.05
