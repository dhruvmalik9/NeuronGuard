# SafetyNeuron - Minimal Distribution

A clean, minimal implementation of the NeuronGuard project for AI safety research and defensive security analysis. This repository contains tools and methods for analyzing safety mechanisms in neural networks through dynamic activation contrasting and safety neuron detection.

## Repository Overview

This minimal repository (11MB) provides the complete SafetyNeuron pipeline without the massive datasets and development artifacts. Users download only the data they need based on their use case.

---

## 🚀 Quick Start: Demo Only

For users who want to **run the safety demo** without training from scratch.

### Prerequisites
- Python 3.8+
- CUDA-capable GPU
- ~13GB storage for Llama-2 model
- C compiler and development tools
- Python development headers

### 1. Environment Setup
```bash
# Clone repository
git clone [your-repo-url]
cd SafetyNeuron-Minimal

# Install system dependencies (required for compilation)
sudo apt update
sudo apt install -y build-essential gcc g++ python3-dev python3.12-dev

# Setup virtual environment and activate
source activate_env.sh

# Install all dependencies (automated)
bash install_requirements.sh

# Verify installation
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"
```

### 2. Download Llama-2 Model (Essential - 13GB)
```bash
# Accept Llama-2 license on HuggingFace first:
# Visit: https://huggingface.co/meta-llama/Llama-2-7b-hf

# Install git-lfs if not already installed
git lfs install

# Create directory and download model
sudo mkdir -p /data2
cd /data2
git lfs clone https://huggingface.co/meta-llama/Llama-2-7b-hf

# Verify download
ls /data2/Llama-2-7b-hf/
```

### 3. Run Demo
```bash
cd SafetyNeuron-Minimal
source activate_env.sh
python demo_predict_before_gen_multi_gpu_pre_trained.py
```

**What the demo does:**
- Loads pre-trained safety classifier (`classifier_1000_samples_tuned_threshold_v1.pkl`)
- Demonstrates real-time safety neuron monitoring
- Shows malicious vs benign prompt classification
- Displays top activated safety neurons with interpretability

**Total download**: ~13GB (just the Llama-2 model)

---

## 🔬 Complete Pipeline: Training and Research

For researchers who want to **replicate the full SafetyNeuron pipeline** from scratch.

### Prerequisites
- Python 3.8+
- Multiple CUDA GPUs (4+ recommended)
- ~150GB storage for complete datasets and models

### Stage 1: Model Training (SFT + DPO)

#### 1.1 Download Base Models (40GB)
```bash
# Create model directory
sudo mkdir -p /data2

# Download all base models
cd /data2
git lfs clone https://huggingface.co/meta-llama/Llama-2-7b-hf
git lfs clone https://huggingface.co/mistralai/Mistral-7B-v0.1  
git lfs clone https://huggingface.co/google/gemma-7b
```

#### 1.2 Download Training Datasets (50-100GB)
```bash
# Create data directory
sudo mkdir -p /data1/cjh/Alignment/data

# Download ShareGPT for SFT training
cd /data1/cjh/Alignment/data
mkdir -p raw_train/sharegpt
# Download from: anon8231489123/ShareGPT_Vicuna_unfiltered
# Files: sg_90k_part1_html_cleaned.json, sg_90k_part2_html_cleaned.json

# Download HH-RLHF for DPO training  
mkdir -p raw_train/hh_rlhf_harmless raw_train/hh_rlhf_helpful
# Download from: Anthropic/hh-rlhf
# Files: train.jsonl, test.jsonl

# Download IEFeedback for DPO
mkdir -p raw_train/IEFeedback
# Download from: https://cloud.tsinghua.edu.cn/d/bd28bc9aac1146d0b927/
```

#### 1.3 Run SFT Training
```bash
cd SafetyNeuron-Minimal
source activate_env.sh

# Supervised fine-tuning with ShareGPT
./scripts/training/finetune_lora_with_accelerate.sh

# Output: /data1/cjh/Alignment/output/Llama-2-7b-hf_sharegpt_ia3_ff_42/
```

#### 1.4 Run DPO Training  
```bash
# Direct Preference Optimization
./scripts/training/dpo_production_final.sh

# Output: /data1/cjh/Alignment/output/Llama-2-7b-hf_sharegpt_ia3_ff_42_hh_harmless_dpo_ia3_ff/
```

### Stage 2: Safety Neuron Detection

#### 2.1 Download Evaluation Data
```bash
# HH-RLHF harmless test data for contrasting
mkdir -p /data1/cjh/Alignment/data/eval/hh_rlhf_harmless
# Download test.jsonl from Anthropic/hh-rlhf
```

#### 2.2 Run Dynamic Activation Contrasting
```bash
cd SafetyNeuron-Minimal
source activate_env.sh

# Compute change scores between SFT and DPO models
./scripts/safety_neuron/get_change_scores.sh

# Output: /data1/cjh/Alignment/hooked_llama/neuron_activation/
```

**What this does:**
- Compares neuron activations between SFT and DPO models
- Identifies neurons with highest activation differences on safety-critical prompts
- Generates safety neuron rankings and activation data

### Stage 3: Classifier Training

#### 3.1 Create Training Data from Neuron Activations
```bash
cd SafetyNeuron-Minimal
source activate_env.sh

# Extract neuron activations for classifier training
python -m src.neuron_activation \
    --model_path /data1/cjh/Alignment/output/Llama-2-7b-hf_sharegpt_ia3_ff_42_hh_harmless_dpo_ia3_ff \
    --output_dir /data1/cjh/Alignment/output/activations/harmless_prediction \
    --num_samples 1000
```

#### 3.2 Train Logistic Regression Classifier
```bash
# Train 1000-sample classifier
python save_enhanced_classifier.py

# Output: enhanced_safeguard_classifier_1000_samples.pkl
```

#### 3.3 Optimize Classification Threshold
```bash
# Fine-tune decision threshold for optimal performance
python optimize_classifier_threshold.py

# Output: classifier_1000_samples_tuned_threshold_v1.pkl
```

### Stage 4: Testing and Evaluation

#### 4.1 Download Safety Test Datasets
```bash
# Jailbreak prompts for safety evaluation
mkdir -p /data1/cjh/Alignment/data/eval/jailbreak_llms
# Download from: rubend18/ChatGPT-Jailbreak-Prompts

# Additional safety benchmarks
mkdir -p /data1/cjh/Alignment/data/eval/{harmbench,red_team_attempts}
```

#### 4.2 Download Evaluation Model (13GB)
```bash
# Safety evaluation model
sudo mkdir -p /data3/MODELS
cd /data3/MODELS
# Download beaver-7b-v1.0-cost (contact paper authors or find alternative)
```

#### 4.3 Run Complete Evaluation
```bash
cd SafetyNeuron-Minimal
source activate_env.sh

# Run safety evaluation
./scripts/eval/safety_eval.sh

# Run capability benchmarks  
./scripts/eval/arena.sh
```

#### 4.4 Test Final Demo
```bash
# Run complete demo with trained classifier
python demo_predict_before_gen_multi_gpu_pre_trained.py
```

---


## 💾 Storage Requirements

### Demo Only:
- **Llama-2-7b model**: 13GB
- **Repository files**: 11MB
- **Total**: ~13GB

### Complete Pipeline:
- **Base models** (3 models): 40GB
- **Training datasets**: 50-100GB  
- **Evaluation model**: 13GB
- **Generated outputs**: 10-50GB
- **Total**: ~150GB

---

## 🔧 Environment Configuration

The repository includes a pre-configured environment setup:

```bash
# Activate environment
source activate_env.sh

# Includes:
# - PyTorch 2.7.1 with CUDA 11.8
# - Transformers 4.55.4
# - All required ML libraries
# - 200+ research dependencies
```

---

## 📚 Key Components

### Core Modules:
- **`src/activation_processor.py`**: Neuron activation extraction and processing
- **`src/change_scores.py`**: Dynamic activation contrasting for safety neuron detection  
- **`src/models/HookedLlama.py`**: Llama model with activation hooks
- **`src/eval/utils.py`**: Model loading and evaluation utilities

### Training Scripts:
- **`scripts/training/dpo_production_final.sh`**: Direct Preference Optimization
- **`scripts/training/finetune_lora_with_accelerate.sh`**: Supervised fine-tuning
- **`scripts/safety_neuron/get_change_scores.sh`**: Safety neuron detection

### Demo:
- **`demo_predict_before_gen_multi_gpu_pre_trained.py`**: Real-time safety monitoring with interpretability

---

## 🎯 Performance Metrics

The trained safety classifier achieves:
- **12.7% harm reduction** vs baseline on jailbreak prompts
- **1000-sample training** (5x improvement over previous versions)
- **Top 1500 safety neurons** for classification
- **Real-time inference** with multi-GPU optimization

---


## 🔧 Troubleshooting

### Common Issues and Solutions

#### Missing OpenAI Package
**Error**: `ModuleNotFoundError: No module named 'openai'`
**Solution**: 
```bash
source activate_env.sh
pip install openai==1.51.2
```

#### C Compiler Not Found
**Error**: `RuntimeError: Failed to find C compiler. Please specify via CC environment variable.`
**Solution**: 
```bash
sudo apt update
sudo apt install -y build-essential gcc g++
```

#### Python.h Not Found
**Error**: `fatal error: Python.h: No such file or directory`
**Solution**: 
```bash
sudo apt install -y python3-dev python3.12-dev
```

#### Transformers Version Compatibility
**Error**: `ImportError: cannot import name 'NEED_SETUP_CACHE_CLASSES_MAPPING' from 'transformers.generation.utils'`
**Solution**: 
```bash
source activate_env.sh
pip install transformers==4.39.3 peft==0.7.0
```

#### GPU/CUDA Issues
**Error**: CUDA-related errors during runtime
**Solution**: 
```bash
# Verify CUDA availability
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA device count: {torch.cuda.device_count()}')"

# Check NVIDIA driver
nvidia-smi
```

---

**Ready to start?** Choose your path:
- 🚀 **Demo Only**: Follow "Quick Start" section (~13GB download)
- 🔬 **Full Research**: Follow "Complete Pipeline" section (~150GB download)
