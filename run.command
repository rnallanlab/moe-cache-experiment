#!/bin/bash
# One-click runner for the MoE expert-cache experiment.
# Everything stays inside this folder: .venv (Python packages), .hf_cache (model weights).
# First run downloads PyTorch etc. (~1 GB) and OLMoE-1B-7B-0125-Instruct (~14 GB).
set -eo pipefail
cd "$(dirname "$0")"
export HF_HOME="$PWD/.hf_cache" PIP_NO_CACHE_DIR=1 PYTORCH_ENABLE_MPS_FALLBACK=1
LOG="run_log.txt"
exec > >(tee "$LOG") 2>&1
echo "=== MoE expert-cache experiment: $(date) ==="

mem_gb=$(( $(sysctl -n hw.memsize) / 1073741824 ))
echo "Memory: ${mem_gb} GB"
if [ "$mem_gb" -lt 16 ]; then
  echo "WARNING: the model needs ~14 GB; with ${mem_gb} GB it will swap heavily or fail. Using --tokens 80."
  TOKENS=80
else
  TOKENS=200
fi

PY=""
for c in python3.12 python3.11 python3.13 python3.10 python3; do
  if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)'; then PY="$c"; break; fi
done
[ -n "$PY" ] || { echo "Need Python 3.10+"; exit 1; }
echo "Python: $($PY --version)"

[ -d .venv ] || "$PY" -m venv .venv
source .venv/bin/activate
python -m pip install -q --upgrade pip
python -m pip install -q torch transformers accelerate numpy
python -c "import torch, transformers; print('torch', torch.__version__, '| transformers', transformers.__version__, '| MPS', torch.backends.mps.is_available())"

python moe_expert_cache.py --selftest > selftest_log.txt && echo "selftest OK"
python moe_expert_cache.py --tokens "$TOKENS" "$@"

echo
echo "=== Done: $(date). Results in moe_results.json and run_log.txt. You can close this window. ==="
