#!/usr/bin/env bash
# Setup script for fine-tuning NVIDIA GR00T N1.7 with LeRobot on JarvisLabs.ai.
# Everything is installed under /home so files persist when you pause the instance.
set -euo pipefail

WORKDIR="/home/lerobot"

echo "=== 1. Checking NVIDIA GPU ==="
nvidia-smi

echo "=== 2. Installing uv (fast Python package manager) ==="
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "=== 3. Cloning LeRobot into ${WORKDIR} ==="
if [ ! -d "${WORKDIR}" ]; then
  git clone https://github.com/huggingface/lerobot.git "${WORKDIR}"
fi
cd "${WORKDIR}"

echo "=== 4. Creating Python 3.12 virtualenv & installing lerobot[groot,training] ==="
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[groot,training]" zstandard

echo "=== 5. Checking PyTorch CUDA & GR00T imports ==="
python -c "
import torch, lerobot
from lerobot.policies.groot.configuration_groot import GrootConfig
print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0), '| VRAM GB:', round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
print('GrootConfig OK:', GrootConfig().embodiment_tag)
"

echo ""
echo "=== Setup complete! ==="
echo "Next steps:"
echo "  1. Activate env:  source ${WORKDIR}/.venv/bin/activate"
echo "  2. Login to HF:   hf auth login   (accept license at https://huggingface.co/nvidia/GR00T-N1.7-3B)"
echo "  3. Optional W&B:  wandb login"
echo "  4. Run training:  bash /home/jarvislabs_train_groot_n17.sh"
