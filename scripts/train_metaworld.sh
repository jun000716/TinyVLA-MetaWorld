#!/bin/bash
# Training script for TinyVLA on Meta-World MT50
#
# Key differences from the real-robot train.sh:
#   --action_dim 4        Meta-World uses 4D actions [dx, dy, dz, gripper]
#   --state_dim  7        Sawyer arm qpos[:7] (joint angles)
#   --chunk_size 20       from HuggingFace TinyVLA-droid_diffusion_metaworld config
#   --task_name  metaworld_mt50   trains on all 50 tasks jointly
#   --pretrain_image_size 480     Meta-World renders 480x480 (square, no resize needed)
#
# Usage:
#   ./scripts/train_metaworld.sh [easy|medium|hard|very_hard|mt50]
#
# Set VLM_PATH to the pretrained LLaVA-Pythia weights before running.

DIFFICULTY=${1:-mt50}   # default: train on all 50 tasks
ACTION_HEAD=droid_diffusion
VLM_PATH=/home/jun/TinyVLA/pretrained/Llava-Pythia-1.3B

# ── wandb settings ────────────────────────────────────────────────────────────
export WANDB_PROJECT="tinyvla-metaworld"
export WANDB_RUN_NAME="tinyvla_1.3b_${DIFFICULTY}_$(date +%m%d_%H%M)"

# Map difficulty arg to TASK_CONFIGS key
case "$DIFFICULTY" in
  easy)      TASK_NAME=metaworld_easy      ;;
  medium)    TASK_NAME=metaworld_medium    ;;
  hard)      TASK_NAME=metaworld_hard      ;;
  very_hard) TASK_NAME=metaworld_very_hard ;;
  mt50|all)  TASK_NAME=metaworld_mt50      ;;
  *)         TASK_NAME=$DIFFICULTY         ;;   # allow passing a single task name directly
esac

OUTPUT=./output/tinyvla_metaworld_${DIFFICULTY}_llava_pythia_lora

if [ -d "$OUTPUT" ]; then
    echo "Output dir exists: $OUTPUT"
else
    mkdir -p "$OUTPUT"
fi
cp ./scripts/train_metaworld.sh "$OUTPUT"

# Number of GPUs (reduce --num_gpus if you have fewer)
NUM_GPUS=$(python3 -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo 1)
echo "Training on $NUM_GPUS GPU(s), task: $TASK_NAME"

deepspeed --master_port 29601 --num_gpus=$NUM_GPUS --num_nodes=1 ./train_tinyvla.py \
  --deepspeed llava-pythia/scripts/zero2.json \
  --lora_enable True \
  --lora_module 'vit llm' \
  --load_pretrain False \
  --pretrain_image_size 480 \
  --lora_r 64 \
  --lora_alpha 256 \
  --non_lora_lr 2e-5 \
  --task_name "$TASK_NAME" \
  --model_name_or_path "$VLM_PATH" \
  --version v0 \
  --tune_mm_mlp_adapter True \
  --freeze_vision_tower True \
  --freeze_backbone True \
  --mm_use_im_start_end False \
  --mm_use_im_patch_token False \
  --image_aspect_ratio pad \
  --group_by_modality_length False \
  --bf16 True \
  --output_dir "$OUTPUT" \
  --max_steps 10000 \
  --per_device_train_batch_size 16 \
  --gradient_accumulation_steps 16 \
  --save_strategy "steps" \
  --save_steps 1000 \
  --save_total_limit 10 \
  --learning_rate 2e-4 \
  --weight_decay 0. \
  --warmup_ratio 0.005 \
  --lr_scheduler_type "cosine" \
  --logging_steps 10 \
  --tf32 True \
  --model_max_length 2048 \
  --gradient_checkpointing True \
  --dataloader_num_workers 4 \
  --lazy_preprocess True \
  --action_head_type $ACTION_HEAD \
  --action_dim 4 \
  --state_dim 7 \
  --chunk_size 20 \
  --use_state True \
  --concat "token_cat" \
  --window_size 6 \
  --report_to wandb \
  --logging_dir "$OUTPUT/log"

# Copy preprocessor config to each checkpoint directory
for dir in "$OUTPUT"/*/; do
    if [[ "$(basename "$dir")" == *"checkpoint"* ]]; then
        cp llava-pythia/preprocessor_config.json "$dir"
    fi
done
