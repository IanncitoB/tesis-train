# tesis-train

Código mínimo para entrenar los finetunes de la tesis (GRPO y SFT de Qwen3-4B con Unsloth) en una instancia GPU de EC2. Los datos y los modelos van por S3, no por este repo. La evaluación se hace en otra máquina.

```
scripts/12b_finetune_grpo.py   GRPO (recompensa verificable numérica)
scripts/12_finetune_unsloth.py SFT / QLoRA
scripts/synthetic_gen/         verificador de respuestas (verify.py + units.py)
cloud/setup_instance.sh        instalación única en la instancia
cloud/run_and_stop.sh          entrena, sube a S3 y apaga la instancia
requirements-train.txt         versiones exactas del entorno de entrenamiento
```

## Una corrida (desde la PC, PowerShell)

```powershell
$ID = "<instance-id>"; $B = "<bucket>"
aws login                                                         # si venció la sesión
aws s3 cp limpio/data/finetune/band246 "s3://$B/data/band246" --recursive
aws ec2 start-instances --instance-ids $ID; aws ec2 wait instance-running --instance-ids $ID
$dns = aws ec2 describe-instances --instance-ids $ID --query "Reservations[0].Instances[0].PublicDnsName" --output text
ssh -i ~/.ssh/tesis-gpu.pem ubuntu@$dns
```

En la instancia:

```bash
tmux new -s run
bash ~/tesis-train/cloud/run_and_stop.sh band246 b246_g12 60 --no-eval \
    --num-generations 12 --batch-size 2 --grad-accum 6 --lr 3e-5 --beta 0 --epochs 3 \
    --max-completion-length 4096 --max-seq-length 4864 --save-steps 37 --save-total-limit 0
# Ctrl-b d  (desconecta tmux; el entrenamiento sigue). Después: exit
```

Al terminar (o si falla, o pasado el tope de horas) sube todo a `s3://<bucket>/models/<run>/` y se apaga sola.

```powershell
aws s3 cp "s3://$B/models/b246_g12/train.log" - | Select-Object -Last 20    # progreso, sin conectarse
aws s3 sync "s3://$B/models/b246_g12" limpio/models/finetuned/b246_g12      # traer el modelo
```

- Retomar (spot o crash): mismos argumentos con `RESUME=1 bash ... run_and_stop.sh ...`.
- Depurar sin que se apague: `NO_SHUTDOWN=1 bash ... run_and_stop.sh ...`.
- Qué está prendido: `aws ec2 describe-instances --filters Name=instance-state-name,Values=running,pending --query "Reservations[].Instances[].[InstanceId,InstanceType,LaunchTime]" --output table`

## Actualizar

- Código: editar, `git push`. `run_and_stop.sh` hace `git pull` al arrancar.
- Entorno: cambiar `requirements-train.txt`, push, y en la instancia `git pull && bash cloud/setup_instance.sh <bucket>`.
