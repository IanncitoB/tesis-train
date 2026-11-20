#!/usr/bin/env bash
# Entrena en la instancia, sube todo a S3 y APAGA la instancia al terminar (también si crashea,
# hay OOM o se pasa del tiempo máximo).
#
# Uso (en la instancia, adentro de tmux):
#   bash ~/tesis-train/cloud/run_and_stop.sh <data_exp> <run> <horas_max> [args de 12b...]
#
#   data_exp  carpeta de s3://<bucket>/data/<data_exp>/ con rl_prompts.jsonl (p.ej. band246)
#   run       nombre de la corrida: el resultado va a s3://<bucket>/models/<run>/
#   horas_max corte duro (después de eso se mata el entrenamiento y se apaga igual)
#
# Ejemplo (smoke):
#   bash ~/tesis-train/cloud/run_and_stop.sh band246 smoke_g6 1 --no-eval --num-generations 6 \
#       --batch-size 1 --grad-accum 6 --lr 3e-5 --beta 0 --max-completion-length 4096 \
#       --max-seq-length 4864 --max-steps 3 --save-steps 2 --save-total-limit 0
#
# Variables opcionales:
#   NO_SHUTDOWN=1  no apagar al final (para depurar con la instancia prendida)
#   RESUME=1       agrega --resume (retoma del último checkpoint; primero baja de S3 lo que haya)
#
# Todo va adentro de main(): bash lee el archivo entero antes de ejecutar, así un `git pull`
# que modifique este script durante la corrida no rompe la ejecución en curso.

# Variables globales (no `local`): el trap EXIT las usa.
main() {
  set -uo pipefail
  if [ $# -lt 3 ]; then
    echo "uso: run_and_stop.sh <data_exp> <run> <horas_max> [args de 12b...]"; exit 2
  fi
  DATA_EXP="$1"; RUN="$2"; HOURS="$3"; shift 3

  # TESIS_BUCKET, VENV, HF_HOME (los escribe setup_instance.sh; el bucket no está en el repo)
  # shellcheck disable=SC1090
  source ~/.tesis-train.env
  REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  WORK=~/work
  OUT="$WORK/models/finetuned/$RUN"
  S3="s3://$TESIS_BUCKET"
  mkdir -p "$WORK/data/finetune/$DATA_EXP" "$OUT"
  LOG="$OUT/train.log"; GPULOG="$OUT/gpu.log"

  sync_up() { aws s3 sync "$OUT" "$S3/models/$RUN" --only-show-errors; }

  SYNC_PID=""; GPU_PID=""
  cleanup() {
    local rc=$?
    [ -n "$SYNC_PID" ] && kill "$SYNC_PID" 2>/dev/null
    [ -n "$GPU_PID" ] && kill "$GPU_PID" 2>/dev/null
    echo "[run] fin, exit code $rc, $(date -Is)" | tee -a "$LOG"
    sync_up && echo "[run] subido a $S3/models/$RUN/"
    if [ "${NO_SHUTDOWN:-0}" != "1" ]; then
      echo "[run] apagando la instancia"; sudo shutdown -h now
    fi
  }
  trap cleanup EXIT

  # tee -a: con RESUME el log acumula todas las tandas de la misma corrida.
  echo "[run] $(date -Is) data=$DATA_EXP run=$RUN horas_max=$HOURS resume=${RESUME:-0}" | tee -a "$LOG"
  git -C "$REPO" pull --ff-only 2>&1 | tee -a "$LOG" || echo "[run] WARN: git pull falló, sigo con el código local" | tee -a "$LOG"
  aws s3 sync "$S3/data/$DATA_EXP/" "$WORK/data/finetune/$DATA_EXP/" --only-show-errors
  if [ ! -s "$WORK/data/finetune/$DATA_EXP/rl_prompts.jsonl" ]; then
    echo "[run] ERROR: no está $S3/data/$DATA_EXP/rl_prompts.jsonl" | tee -a "$LOG"; exit 1
  fi

  local EXTRA=()
  if [ "${RESUME:-0}" = "1" ]; then
    # Trae checkpoints si la EBS no los tiene (instancia nueva). Sin los logs: pisarían el actual.
    aws s3 sync "$S3/models/$RUN" "$OUT" --only-show-errors \
      --exclude "*.log" --exclude "run_info.txt"
    EXTRA+=(--resume)
  fi

  {
    echo "commit: $(git -C "$REPO" rev-parse --short HEAD)"
    echo "instance: $(curl -s -m 2 -H "X-aws-ec2-metadata-token: $(curl -s -m 2 -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60')" http://169.254.169.254/latest/meta-data/instance-type)"
    echo "args: $* ${EXTRA[*]}"
    "$VENV/bin/pip" freeze | grep -iE '^(torch|unsloth|unsloth_zoo|trl|transformers|peft|bitsandbytes|vllm)=='
  } > "$OUT/run_info.txt" 2>&1

  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv -l 60 > "$GPULOG" 2>&1 &
  GPU_PID=$!
  ( while sleep 900; do aws s3 sync "$OUT" "$S3/models/$RUN" --only-show-errors; done ) &
  SYNC_PID=$!

  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  export HF_HOME PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
  cd "$WORK"
  timeout --signal=INT --kill-after=5m "${HOURS}h" \
    "$VENV/bin/python" "$REPO/scripts/12b_finetune_grpo.py" \
      --exp "$RUN" \
      --prompts "data/finetune/$DATA_EXP/rl_prompts.jsonl" \
      --out "models/finetuned/$RUN/grpo" \
      "$@" "${EXTRA[@]}" 2>&1 | tee -a "$LOG"
  local RC=${PIPESTATUS[0]}
  [ "$RC" = "124" ] && echo "[run] se alcanzó el tope de ${HOURS} h" | tee -a "$LOG"
  exit "$RC"
}

main "$@"
