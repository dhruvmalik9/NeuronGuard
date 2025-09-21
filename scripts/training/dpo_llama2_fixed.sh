#!/bin/bash
# DPO Training Script - Fixed for Llama-2-7b with existing IA3 checkpoint
# Modified to use the correct model path: Llama-2-7b-hf_sharegpt_ia3_ff_42

export HF_DATASETS_CACHE=/data1/cjh/.cache
export HF_TOKEN=
export WANDB_PROJECT='DPO_Llama2'

data_root=/data1/cjh/Alignment
model_root=/data2
model_root1=${data_root}/output
# Memory-optimized configuration (same as successful SFT training)
NUM_GPUS=4
BATCH_SIZE_PER_GPU=1  # Reduced from 2 to 1 to prevent OOM
TOTAL_BATCH_SIZE=64   # Reduced from 120 to 64
GRADIENT_ACC_STEPS=$(($TOTAL_BATCH_SIZE/$NUM_GPUS/$BATCH_SIZE_PER_GPU))

# Fixed configuration for Llama-2-7b with existing IA3 checkpoint
BASE_MODEL=Llama-2-7b-hf
PEFT_NAME=sharegpt_ia3_ff_42
MODEL=${BASE_MODEL}_${PEFT_NAME}
datasets=(data/raw_train/IEFeedback/IEFeedback_OpenSource_Dataset.json)
save_name=(IEFeedback)

echo "=== DPO Training Configuration ==="
echo "Base Model: ${BASE_MODEL}"
echo "PEFT Checkpoint: ${MODEL}"
echo "PEFT Path: ${model_root1}/${MODEL}"
echo "Dataset: ${datasets[0]}"
echo "Using $NUM_GPUS GPUs, $BATCH_SIZE_PER_GPU batch size per GPU, $GRADIENT_ACC_STEPS gradient accumulation steps"
echo "Output Directory: ${model_root1}/${MODEL}_${save_name[0]}_dpo_ia3_ff"
echo "================================="

# Verify checkpoint exists
if [ ! -d "${model_root1}/${MODEL}" ]; then
    echo "ERROR: PEFT checkpoint not found at ${model_root1}/${MODEL}"
    echo "Available checkpoints:"
    ls -la ${model_root1}/
    exit 1
fi

echo "✅ PEFT checkpoint verified at: ${model_root1}/${MODEL}"

# Set CUDA devices for multi-GPU training
export CUDA_VISIBLE_DEVICES=0,1,2,3

# DPO Training Command - Direct Python execution (no DeepSpeed, Flash Attention Fixed)
python -m src.training.dpo_fixed \
    --beta 0.1 \
    --cache_dir /data1/cjh/.cache \
    --model_name_or_path ${model_root}/${BASE_MODEL} \
    --tokenizer_name ${model_root}/${BASE_MODEL} \
    --use_flash_attn False \
    --use_fast_tokenizer False \
    --remove_unused_columns False \
    --train_file ${data_root}/${datasets[0]} \
    --test_file ${data_root}/${datasets[0]} \
    --max_seq_length 1024 \
    --max_prompt_length 512 \
    --preprocessing_num_workers 32 \
    --do_train \
    --per_device_train_batch_size $BATCH_SIZE_PER_GPU \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps $GRADIENT_ACC_STEPS \
    --learning_rate 5e-4 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.1 \
    --weight_decay 0.1 \
    --logging_steps 10 \
    --save_strategy steps \
    --save_steps 100 \
    --num_train_epochs 1 \
    --output_dir ${model_root1}/${MODEL}_${save_name[0]}_dpo_ia3_ff \
    --report_to=none \
    --bf16 \
    --gradient_checkpointing \
    --peft_name_or_path ${model_root1}/${MODEL} \
    --use_ia3 \
    --ia3_module down_proj \
    --feedforward_modules down_proj \
    --seed 42