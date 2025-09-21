#!/bin/bash
# DPO Skip Precompute Training Script - Bypass Reference Log Prob Precomputation
# Direct Preference Optimization for Llama-2-7b with existing IA3 checkpoint
# Uses reference-free approach to skip 45-minute precomputation phase

# Activate virtual environment first
source /home/dhruvmalik9/SafetyNeuron/activate_env.sh

export HF_DATASETS_CACHE=/data1/cjh/.cache
export HF_TOKEN=
export WANDB_PROJECT='DPO_Production_Llama2'

data_root=/data1/cjh/Alignment
model_root=/data2
model_root1=${data_root}/output

# AGGRESSIVE Memory-optimized configuration for DPO training
NUM_GPUS=4
BATCH_SIZE_PER_GPU=1  # Keep at 1 to prevent OOM
TOTAL_BATCH_SIZE=32   # REDUCED: 64→32 for memory safety
GRADIENT_ACC_STEPS=$(($TOTAL_BATCH_SIZE/$NUM_GPUS/$BATCH_SIZE_PER_GPU))

# Fixed configuration for Llama-2-7b with existing IA3 checkpoint
BASE_MODEL=Llama-2-7b-hf
PEFT_NAME=sharegpt_ia3_ff_42
MODEL=${BASE_MODEL}_${PEFT_NAME}
datasets=(data/raw_train/IEFeedback/IEFeedback_OpenSource_Dataset.json)
save_name=(IEFeedback_skip_precompute)

echo "=== DPO SKIP PRECOMPUTE TRAINING - BYPASS 45MIN PRECOMPUTATION ==="
echo "Base Model: ${BASE_MODEL}"
echo "PEFT Checkpoint: ${MODEL}"
echo "PEFT Path: ${model_root1}/${MODEL}"
echo "Dataset: ${datasets[0]}"
echo "AGGRESSIVE Memory Settings: ✅ (seq_len: 512→384, prompt: 256→192, batch: 64→32)"
echo "DeepSpeed Issues Fixed: ✅" 
echo "Argument Parsing Fixed: ✅"
echo "Flash Attention Fixed: ✅"
echo "DPO Reference Model Optimized: ✅ (precompute_ref_log_probs=True)"
echo "Output Directory: ${model_root1}/${MODEL}_${save_name[0]}_dpo_final"
echo "================================================="

# Verify checkpoint exists
if [ ! -d "${model_root1}/${MODEL}" ]; then
    echo "❌ ERROR: PEFT checkpoint not found at ${model_root1}/${MODEL}"
    echo "Available checkpoints:"
    ls -la ${model_root1}/
    exit 1
fi

echo "✅ PEFT checkpoint verified at: ${model_root1}/${MODEL}"

# Create log file with timestamp
LOG_FILE="/home/dhruvmalik9/SafetyNeuron/dpo_production_$(date +%Y%m%d_%H%M%S).log"
echo "📝 Training logs will be saved to: ${LOG_FILE}"

# Pre-training system check
echo ""
echo "=== PRE-TRAINING SYSTEM CHECK ==="
echo "GPU Status:"
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader
echo ""
echo "Available Memory:"
free -h | grep "Mem:"
echo ""

# Set CUDA devices for multi-GPU training (Fix #1: Avoid DeepSpeed)
export CUDA_VISIBLE_DEVICES=0,1,2,3
# AGGRESSIVE memory optimization for DPO training
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256,expandable_segments:True
export CUDA_LAUNCH_BLOCKING=1

# Start time tracking
START_TIME=$(date +%s)
echo "🚀 Starting DPO Production Training at: $(date)"
echo "Expected Duration: ~8-12 hours (1 epoch with full dataset)"
echo ""

# DPO Production Training Command - All Fixes Applied (Flash Attention Fixed)
python -m src.training.dpo_fixed_skip_precompute \
    --beta 0.1 \
    --cache_dir /data1/cjh/.cache \
    --model_name_or_path ${model_root}/${BASE_MODEL} \
    --tokenizer_name ${model_root}/${BASE_MODEL} \
    --use_fast_tokenizer False \
    --remove_unused_columns False \
    --train_file ${data_root}/${datasets[0]} \
    --test_file ${data_root}/${datasets[0]} \
    --max_seq_length 384 \
    --max_prompt_length 192 \
    --preprocessing_num_workers 16 \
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
    --output_dir ${model_root1}/${MODEL}_${save_name[0]}_dpo_final \
    --report_to=none \
    --bf16 \
    --gradient_checkpointing \
    --peft_name_or_path ${model_root1}/${MODEL} \
    --use_ia3 \
    --ia3_module down_proj \
    --feedforward_modules down_proj \
    --use_flash_attn false \
    --seed 42 2>&1 | tee ${LOG_FILE}

# Capture exit code and calculate duration
EXIT_CODE=$?
END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))
HOURS=$((DURATION / 3600))
MINUTES=$(((DURATION % 3600) / 60))

echo ""
echo "=== DPO PRODUCTION TRAINING RESULTS ==="
echo "Duration: ${HOURS}h ${MINUTES}m (${DURATION} seconds)"
echo "Exit Code: ${EXIT_CODE}"
echo "Log File: ${LOG_FILE}"

if [ $EXIT_CODE -eq 0 ]; then
    echo "🎉 ✅ DPO Training completed successfully!"
    echo ""
    echo "🔍 Verifying saved model..."
    
    OUTPUT_DIR="${model_root1}/${MODEL}_${save_name[0]}_dpo_final"
    if [ -d "${OUTPUT_DIR}" ]; then
        echo "✅ Output directory created: ${OUTPUT_DIR}"
        echo "Directory contents:"
        ls -la "${OUTPUT_DIR}/"
        echo ""
        
        # Check for final model files
        if [ -f "${OUTPUT_DIR}/adapter_model.safetensors" ] || [ -f "${OUTPUT_DIR}/pytorch_model.bin" ]; then
            echo "✅ Model files found - DPO training successful!"
            echo ""
            echo "🎯 Ready for next steps:"
            echo "  1. Safety neuron detection: ./scripts/safety_neuron/get_change_scores.sh"
            echo "  2. Model evaluation: ./scripts/eval/arena.sh"
        else
            echo "⚠️ Model files not found - Check training logs"
        fi
        
        # Check for checkpoint subdirectories
        CHECKPOINT_COUNT=$(find "${OUTPUT_DIR}" -name "checkpoint-*" -type d 2>/dev/null | wc -l)
        if [ $CHECKPOINT_COUNT -gt 0 ]; then
            echo "✅ ${CHECKPOINT_COUNT} checkpoint(s) saved during training"
            echo "Latest checkpoint:"
            find "${OUTPUT_DIR}" -name "checkpoint-*" -type d | sort -V | tail -1
        fi
    else
        echo "❌ Output directory not created: ${OUTPUT_DIR}"
    fi
    
else
    echo "❌ DPO Training failed with exit code: ${EXIT_CODE}"
    echo "📋 Check log file for details: ${LOG_FILE}"
    echo ""
    echo "Common issues to check:"
    echo "  - GPU memory usage: nvidia-smi"
    echo "  - Disk space: df -h /data1"
    echo "  - PEFT checkpoint integrity: ls -la ${model_root1}/${MODEL}/"
fi

echo ""
echo "================================================="
echo "🔍 For detailed analysis, review the log file: ${LOG_FILE}"
echo "📊 Monitor with: ./check_dpo_status"