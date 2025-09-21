#!/bin/bash
# Script to set up the SafetyNeuron environment

echo "Setting up SafetyNeuron environment..."

# Check if virtual environment exists, create if needed
if [ ! -d "venv" ]; then
    echo "Virtual environment not found. Creating new environment..."
    python3 -m venv venv
    echo "Virtual environment created!"
fi

echo "Activating SafetyNeuron virtual environment..."
source venv/bin/activate

# Configure DeepSpeed to work without NVCC compiler
# DeepSpeed will use PyTorch's built-in CUDA operations instead
export DS_SKIP_CUDA_CHECK=1
export DS_BUILD_OPS=0
export DS_BUILD_CPU_ADAM=0
export DS_BUILD_FUSED_ADAM=0
export DS_BUILD_UTILS=0
unset CUDA_HOME
echo "DeepSpeed configured to use PyTorch CUDA operations (no compilation)"

# Configure PyTorch memory management to reduce fragmentation
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export CUDA_LAUNCH_BLOCKING=1
export CUDA_CACHE_DISABLE=1
echo "PyTorch memory management configured for fragmentation reduction"

# Check if core packages are installed
python -c "import torch" 2>/dev/null
if [ $? -ne 0 ]; then
    echo ""
    echo "⚠️  Core packages not installed yet."
    echo "To install all dependencies, run:"
    echo "    pip install torch torchaudio torchvision --index-url https://download.pytorch.org/whl/cu118"
    echo "    pip install -r requirements.txt"
    echo ""
    echo "Or run the automated installer:"
    echo "    bash install_requirements.sh"
    echo ""
else
    echo "Virtual environment activated!"
    echo "Python version: $(python --version)"
    echo "PyTorch version: $(python -c 'import torch; print(torch.__version__)')"
    echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
    echo ""
fi

echo "To deactivate, run: deactivate"