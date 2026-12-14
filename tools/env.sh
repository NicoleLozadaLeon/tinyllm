#!/usr/bin/env bash
# Environment of the measurement session (goes with every table of the report).
nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv 2>/dev/null || echo "no GPU"
nvcc --version 2>/dev/null | tail -2
g++ --version | head -1
cmake --version | head -1
lscpu | grep -E "Model name|^CPU\(s\)"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)" 2>/dev/null
date -u
