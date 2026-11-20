#!/usr/bin/env bash
# Instalación única en la instancia (AMI: Deep Learning Base OSS Nvidia Driver GPU, Ubuntu 22.04).
# Deja el venv, el caché de HF y la config en el disco EBS: sobreviven a stop/start.
#
# Uso:
#   bash ~/tesis-train/cloud/setup_instance.sh <bucket> [version_python] [indice_torch]
#     version_python  default 3.12 (la del venv donde se entrenó b246: 3.12.10)
#     indice_torch    default cu128
#
# Re-correrlo es seguro: si cambió requirements-train.txt, actualiza el venv.
set -euo pipefail
BUCKET="${1:?falta el bucket (p.ej. tesis-ft-xxxx)}"
PY="${2:-3.12}"
TORCH_IDX="${3:-cu128}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV=~/venv-train
HF_HOME=~/hf

cat > ~/.tesis-train.env <<EOF
TESIS_BUCKET=$BUCKET
VENV=$VENV
HF_HOME=$HF_HOME
EOF
echo "[setup] config en ~/.tesis-train.env"

command -v tmux >/dev/null || { sudo apt-get update -y && sudo apt-get install -y tmux; }
command -v aws  >/dev/null || { echo "[setup] ERROR: falta aws cli (la DLAMI lo trae)"; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# uv: instala la versión exacta de Python sin depender de los paquetes de Ubuntu.
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
[ -x "$VENV/bin/python" ] || uv venv --python "$PY" "$VENV"
uv pip install --python "$VENV/bin/python" pip   # para `pip freeze` en run_info.txt

# requirements-train.txt = pip freeze de la máquina donde se entrenó b246. torch viene del índice
# de PyTorch con la CUDA de la instancia; el resto, de PyPI.
uv pip install --python "$VENV/bin/python" \
  -r "$REPO/requirements-train.txt" \
  --extra-index-url "https://download.pytorch.org/whl/$TORCH_IDX" \
  --index-strategy unsafe-best-match

# Pesos: unsloth con load_in_4bit=True usa el repo bnb-4bit; bajar los dos una vez al EBS.
HF_HOME="$HF_HOME" "$VENV/bin/python" - <<'EOF'
from huggingface_hub import snapshot_download
for r in ["unsloth/Qwen3-4B-Instruct-2507", "unsloth/qwen3-4b-instruct-2507-unsloth-bnb-4bit"]:
    print("[setup] bajando", r, "->", snapshot_download(r))
EOF

echo "[setup] verificación:"
HF_HOME="$HF_HOME" "$VENV/bin/python" - <<'EOF'
import torch, trl, transformers, peft
print("cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0))
print("torch", torch.__version__, "| trl", trl.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__)
import unsloth
print("unsloth", unsloth.__version__)
EOF
PYTHONIOENCODING=utf-8 "$VENV/bin/python" "$REPO/scripts/12b_finetune_grpo.py" --help | grep -q -- "--resume" \
  && echo "[setup] 12b OK" || { echo "[setup] ERROR: 12b --help"; exit 1; }
aws s3 ls "s3://$BUCKET/" >/dev/null && echo "[setup] acceso a S3 OK"
echo "[setup] listo. Ahora: aws ec2 stop-instances desde tu PC, o lanzar el smoke."
