#!/bin/bash
# Automated installer for SafetyNeuron requirements

echo "🚀 SafetyNeuron Automated Installer"
echo "=================================="

# Ensure virtual environment is activated
if [[ "$VIRTUAL_ENV" == "" ]]; then
    echo "❌ Virtual environment not activated. Please run:"
    echo "   source activate_env.sh"
    echo "   bash install_requirements.sh"
    exit 1
fi

echo "✅ Virtual environment detected: $VIRTUAL_ENV"

# Upgrade pip
echo ""
echo "📦 Upgrading pip..."
pip install --upgrade pip

# Install PyTorch with CUDA support
echo ""
echo "🔥 Installing PyTorch with CUDA 11.8 support..."
pip install torch torchaudio torchvision --index-url https://download.pytorch.org/whl/cu118

# Verify PyTorch installation
echo ""
echo "🧪 Testing PyTorch installation..."
python -c "import torch; print(f'✅ PyTorch {torch.__version__} installed'); print(f'✅ CUDA available: {torch.cuda.is_available()}')"

if [ $? -ne 0 ]; then
    echo "❌ PyTorch installation failed!"
    exit 1
fi

# Install core ML packages
echo ""
echo "🤖 Installing core ML packages..."
pip install transformers datasets accelerate huggingface-hub safetensors

# Install training frameworks (may take time)
echo ""
echo "🏋️  Installing training frameworks..."
pip install peft trl

# Install analysis tools
echo ""
echo "🔍 Installing analysis tools..."
pip install transformer-lens einops fancy-einsum

# Install data science packages
echo ""
echo "📊 Installing data science packages..."
pip install numpy==1.26.2 pandas scikit-learn scipy matplotlib seaborn plotly

# Install utilities
echo ""
echo "🛠️  Installing utilities..."
pip install tqdm pyyaml requests jsonlines tyro beartype jaxtyping

# Install GPU monitoring tools
echo ""
echo "🖥️  Installing GPU monitoring tools..."
pip install nvidia-ml-py nvitop pynvml

# Install optional packages (skip if failed)
echo ""
echo "🎯 Installing optional packages..."
pip install wandb || echo "⚠️ wandb installation failed (optional)"
pip install evaluate || echo "⚠️ evaluate installation failed (optional)"
pip install bitsandbytes || echo "⚠️ bitsandbytes installation failed (optional)"

# Try DeepSpeed (may fail due to NVCC requirement)
echo ""
echo "⚡ Attempting DeepSpeed installation..."
pip install deepspeed || echo "⚠️ DeepSpeed installation failed (will use PyTorch distributed instead)"

# Final verification
echo ""
echo "🎉 Installation Complete!"
echo "========================"
echo ""
python -c "
import torch
import transformers
import numpy as np
import pandas as pd
print(f'✅ PyTorch: {torch.__version__}')
print(f'✅ Transformers: {transformers.__version__}')
print(f'✅ NumPy: {np.__version__}')
print(f'✅ Pandas: {pd.__version__}')
print(f'✅ CUDA Available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'✅ GPU Count: {torch.cuda.device_count()}')
    print(f'✅ Current GPU: {torch.cuda.get_device_name()}')
"

echo ""
echo "🚀 SafetyNeuron environment is ready!"
echo "To test the demo, run:"
echo "   python demo_predict_before_gen_multi_gpu_pre_trained.py"