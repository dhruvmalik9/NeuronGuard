#!/bin/bash
# DPO Test Script - 30 Minute Validation Run
# Tests model saving and CUDA compatibility before full DPO training
# Based on Llama-2-7b-hf_sharegpt_ia3_ff_42 checkpoint

export HF_DATASETS_CACHE=/data1/cjh/.cache
export HF_TOKEN=
export WANDB_PROJECT='DPO_Test_30min'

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
save_name=(test_30min)

echo "=== DPO 30-MINUTE TEST RUN ==="
echo "Base Model: ${BASE_MODEL}"
echo "PEFT Checkpoint: ${MODEL}"
echo "PEFT Path: ${model_root1}/${MODEL}"
echo "Dataset: ${datasets[0]}"
echo "Test Duration: ~30 minutes"
echo "Purpose: Verify model saving and CUDA compatibility"
echo "Output Directory: ${model_root1}/${MODEL}_${save_name[0]}_dpo_test"
echo "=============================="

# Verify checkpoint exists
if [ ! -d "${model_root1}/${MODEL}" ]; then
    echo "ERROR: PEFT checkpoint not found at ${model_root1}/${MODEL}"
    echo "Available checkpoints:"
    ls -la ${model_root1}/
    exit 1
fi

echo "✅ PEFT checkpoint verified at: ${model_root1}/${MODEL}"

# Create log file with timestamp
LOG_FILE="/home/dhruvmalik9/SafetyNeuron/dpo_test_30min_$(date +%Y%m%d_%H%M%S).log"
echo "📝 Training logs will be saved to: ${LOG_FILE}"

# Set DeepSpeed environment variables directly
export DS_SKIP_CUDA_CHECK=1
export DS_BUILD_OPS=0
export DS_BUILD_CPU_ADAM=0
export DS_BUILD_FUSED_ADAM=0
export DS_BUILD_UTILS=0
unset CUDA_HOME

# Start time tracking
START_TIME=$(date +%s)
echo "🚀 Starting DPO test at: $(date)"

# DPO Test Training Command - Modified for 30-minute test
timeout 30m env DS_SKIP_CUDA_CHECK=1 DS_BUILD_OPS=0 DS_BUILD_CPU_ADAM=0 DS_BUILD_FUSED_ADAM=0 DS_BUILD_UTILS=0 deepspeed --include localhost:0,1,2,3 \
    --master_port 29502 \
    --module src.training.dpo \
    --deepspeed configs/ds_configs/stage2_no_offloading.conf \
    --beta 0.1 \
    --cache_dir /data1/cjh/.cache \
    --model_name_or_path ${model_root}/${BASE_MODEL} \
    --tokenizer_name ${model_root}/${BASE_MODEL} \
    --use_flash_attn True \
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
    --evaluation_strategy no \
    --logging_steps 1 \
    --save_strategy steps \
    --save_steps 50 \
    --max_steps 100 \
    --output_dir ${model_root1}/${MODEL}_${save_name[0]}_dpo_test \
    --report_to none \
    --bf16 \
    --gradient_checkpointing \
    --peft_name_or_path ${model_root1}/${MODEL} \
    --use_ia3 \
    --ia3_module down_proj \
    --feedforward_modules down_proj \
    --seed 42 2>&1 | tee ${LOG_FILE}

# Capture exit code
EXIT_CODE=$?
END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))

echo ""
echo "=== TEST RESULTS ==="
echo "Duration: ${DURATION} seconds"
echo "Exit Code: ${EXIT_CODE}"
echo "Log File: ${LOG_FILE}"

if [ $EXIT_CODE -eq 124 ]; then
    echo "✅ Test completed successfully (timeout as expected)"
    echo "🔍 Checking for saved checkpoints..."
    
    OUTPUT_DIR="${model_root1}/${MODEL}_${save_name[0]}_dpo_test"
    if [ -d "${OUTPUT_DIR}" ]; then
        echo "✅ Output directory created: ${OUTPUT_DIR}"
        ls -la "${OUTPUT_DIR}/"
        
        # Check for checkpoint subdirectories
        if ls "${OUTPUT_DIR}"/checkpoint-* 1> /dev/null 2>&1; then
            echo "✅ Checkpoints found - Model saving working correctly!"
            ls -la "${OUTPUT_DIR}"/checkpoint-*/
        else
            echo "⚠️ No checkpoints found - May need more time for first save"
        fi
    else
        echo "❌ Output directory not created"
    fi
    
elif [ $EXIT_CODE -eq 0 ]; then
    echo "✅ Training completed normally"
else
    echo "❌ Training failed with exit code: ${EXIT_CODE}"
    echo "📋 Check log file for details: ${LOG_FILE}"
fi

echo "==================="
echo "🔍 For detailed analysis, review the log file: ${LOG_FILE}"