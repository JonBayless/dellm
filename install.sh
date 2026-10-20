#!/usr/bin/env bash
# dellm installer: WSL2 / Linux (CUDA or CPU) and macOS (Apple Silicon / MPS).
# Installs into the repo at the machine's standard location (CLAUDE.md, "Two machines"):
#   Mac:        /Users/jonathan/AI/projects/DeLLM/DeLLM
#   WSL/Linux:  ~/Projects/dellm/dellm   (not under /mnt/, which is ~10x slower)
# Override with DELLM_DIR=/some/path. First time on a machine:
#   git clone https://github.com/JonBayless/dellm.git <that folder> && bash <that folder>/install.sh
# Safe to re-run. Stops at the first problem and says how to fix it.
set -euo pipefail
ok()   { printf '  \033[32m✓\033[0m %s\n' "$*"; }
warn() { printf '  \033[33m!\033[0m %s\n' "$*"; }
die()  { printf '  \033[31m✗\033[0m %s\n' "$*"; exit 1; }
OS=$(uname -s)
if [ "$OS" = Darwin ]; then
  DEFAULT_DIR=/Users/jonathan/AI/projects/DeLLM/DeLLM
else
  DEFAULT_DIR="$HOME/Projects/dellm/dellm"
fi
DELLM_DIR="${DELLM_DIR:-$DEFAULT_DIR}"
[ -f "$DELLM_DIR/requirements.txt" ] && [ -d "$DELLM_DIR/llmdbg" ] || die "no dellm checkout at $DELLM_DIR. Clone it there: git clone https://github.com/JonBayless/dellm.git $DELLM_DIR (or set DELLM_DIR)"
cd "$DELLM_DIR"
here="$(cd "$(dirname "$0")" && pwd)"
[ "$here" = "$(pwd)" ] || warn "this script is in $here but installs into $DELLM_DIR"
echo "Installing into $DELLM_DIR"

echo "1. Environment"
if [ "$OS" = Darwin ]; then
  ok "macOS $(sw_vers -productVersion) ($(uname -m))"
  mem_gb=$(( $(sysctl -n hw.memsize) / 1073741824 ))
  free_gb=$(df -g "$HOME" | awk 'NR==2 {print $4}')
else
  grep -qi microsoft /proc/version 2>/dev/null && ok "running inside WSL" || ok "Linux"
  case "$PWD" in /mnt/*) warn "repo is on the Windows drive ($PWD): file access is ~10x slower. Use ~/Projects/dellm/dellm";; esac
  mem_gb=$(awk '/MemTotal/ {printf "%d", $2/1048576}' /proc/meminfo)
  free_gb=$(df -BG --output=avail "$HOME" | tail -1 | tr -dc 0-9)
fi
[ "$mem_gb" -ge 12 ] && ok "memory: ${mem_gb} GB" || warn "memory: ${mem_gb} GB. Loading a 3B model needs ~12 GB. On WSL raise it in %UserProfile%\\.wslconfig ([wsl2] memory=16GB), then 'wsl --shutdown'"
[ "$free_gb" -ge 20 ] && ok "free disk: ${free_gb} GB" || warn "free disk: ${free_gb} GB (models: 1.5B ~3 GB, 3B ~6 GB, 12B ~24 GB download)"

echo "2. GPU"
CUDA=0
if [ "$OS" = Darwin ]; then
  [ "$(uname -m)" = arm64 ] && ok "Apple Silicon: will use MPS" || warn "Intel Mac: CPU only"
elif command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
  CUDA=1; ok "NVIDIA: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)"
elif [ -e /dev/dxg ]; then
  warn "a GPU is exposed to WSL but nvidia-smi fails. NVIDIA: update the WINDOWS driver (never a Linux one inside WSL), then 'wsl --shutdown'. Continuing on CPU."
else
  warn "no GPU visible: CPU only (1.5B usable, 3B slow)"
fi

echo "3. Python"
PY=""
for c in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then PY=$c; break; fi
done
[ -n "$PY" ] || die "need Python >= 3.10. Ubuntu: sudo apt update && sudo apt install -y python3 python3-venv python3-pip   macOS: brew install python@3.13"
"$PY" -c 'import venv, ensurepip' 2>/dev/null || die "venv missing: sudo apt install -y python3-venv python3-pip"
ok "$("$PY" --version) ($PY)"
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/pip install -q --upgrade pip
echo "   installing packages (torch is ~2.5 GB on Linux; first time takes a while)…"
.venv/bin/pip install -q -r requirements.txt
ok "packages installed"

echo "4. Check"
.venv/bin/python - <<'PY'
import torch, transformers
print(f"  torch {torch.__version__}, transformers {transformers.__version__}")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    x = torch.randn(2048, 2048, device="cuda", dtype=torch.float16); (x @ x).sum().item()
    print(f"  \033[32m✓\033[0m CUDA OK: {p.name}, {p.total_memory/2**30:.1f} GB VRAM (ran a matmul)")
    if p.total_memory / 2**30 < 7.5:
        print("  \033[33m!\033[0m under ~8 GB VRAM: use Qwen/Qwen2.5-1.5B-Instruct, or LLMDBG_QUANT=4bit")
elif torch.backends.mps.is_available():
    x = torch.randn(1024, 1024, device="mps"); (x @ x).sum().item()
    print("  \033[32m✓\033[0m MPS OK (ran a matmul)")
else:
    print("  \033[33m!\033[0m no GPU backend: CPU only")
PY
.venv/bin/python -m pytest -q tests 2>&1 | tail -1

cat <<'TXT'

Gated models (Gemma, Llama): accept the license on the model's Hugging Face page, then log in once:
  .venv/bin/hf auth login        # paste a READ token from huggingface.co/settings/tokens

Run the debugger UI (probes for Qwen 1.5B/3B are included):
  LLMDBG_MODEL=Qwen/Qwen2.5-3B-Instruct .venv/bin/python server.py      # then open http://localhost:7811
Time-travel demo (checkpoint, replay, fork):
  LLMDBG_MODEL=Qwen/Qwen2.5-3B-Instruct .venv/bin/python scripts/timeline_demo.py injection
A new model (e.g. a 12B on a 16 GB card) needs its own probes first:
  export LLMDBG_MODEL=<exact HF id> LLMDBG_QUANT=4bit
  .venv/bin/python scripts/train_probes.py && .venv/bin/python scripts/collect_runs.py && .venv/bin/python scripts/train_misreport_real.py --save
TXT
