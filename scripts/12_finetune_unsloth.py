"""QLoRA SFT de Qwen3-4B con Unsloth sobre UN grupo de entrenamiento (`11_build_training_groups.py`).

Se corre UNA vez por grupo (`--group`), con los MISMOS hiperparámetros en todos los grupos, para que
la única variable entre corridas sea la DATA (la agrupación de configs). Así la comparación posterior
(`13_compare_finetunes.py`) mide el efecto de la config, no del setup de entrenamiento.

Corre en una instancia GPU (AWS): 1 GPU alcanza para Qwen3-4B en 4-bit con Unsloth. Guarda el adapter
LoRA (para servir con `vllm --enable-lora`) y, opcionalmente, el modelo merged en fp16 (`--merge-fp16`).

Dependencias: `requirements-train.txt` (unsloth, trl, peft, bitsandbytes, datasets, accelerate). NO se
instalan en el entorno local liviano; solo en la máquina de training.

Uso (desde limpio/, en la GPU):
    python src/scripts/12_finetune_unsloth.py --exp exp1 --group context_all
    python src/scripts/12_finetune_unsloth.py --exp exp1 --group nocontext_all
    # ... repetir por cada grupo en data/finetune/exp1/groups/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

FINETUNE_DIR = Path("data/finetune")
MODELS_OUT_DIR = Path("models/finetuned")

DEFAULT_BASE_MODEL = "unsloth/Qwen3-4B-Instruct-2507"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--exp", required=True, help="Experimento (subcarpeta bajo data/finetune/).")
    p.add_argument("--group", default=None,
                   help="Nombre del grupo (archivo groups/<group>.jsonl). Con --data, solo nombra "
                        "la carpeta de salida; default: stem del archivo de --data.")
    p.add_argument("--data", type=Path, default=None,
                   help="JSONL de entrenamiento explícito (filas {prompt, response, ...meta}). Sirve "
                        "para entrenar sobre un dataset que no salió de 11_build_training_groups.py "
                        "(p.ej. data/local_teacher/<iter>/qwen3-4b_no_discard.jsonl). Default: "
                        "data/finetune/<exp>/groups/<group>.jsonl.")
    p.add_argument("--base-model", default=DEFAULT_BASE_MODEL,
                   help=f"Modelo base a finetunear. Default: {DEFAULT_BASE_MODEL}.")
    p.add_argument("--out", type=Path, default=None,
                   help="Carpeta de salida del adapter. Default: models/finetuned/<exp>/<group>.")
    # --- Hiperparámetros (mismos defaults para TODOS los grupos) ---
    # Los defaults se bajaron después del diagnóstico de exp_local147: con r=32/lr=2e-4/3 épocas
    # sobre 250 filas (~47 pasos) el finetune degradó significativamente los clusters NO-target
    # (McNemar p=0.017; cluster 82 cayó de 22/31 a 6/31, p=0.0004) sin mejorar el target.
    p.add_argument("--max-seq-length", type=int, default=4096)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--batch-size", type=int, default=8, help="Per-device train batch size.")
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--target-modules", default="attn",
                   help="'attn' (q,k,v,o — default, menos destructivo), 'all' (attn+MLP) o una "
                        "lista separada por comas. Incluir MLP mueve directamente la distribución "
                        "de entropía que lee el predictor del script 13: es la métrica de la "
                        "comparación, así que optimizarla es Goodhart. Usar 'all' sólo a propósito.")
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-steps", type=int, default=-1, help="Tope de steps (para smoke tests). -1 = usar epochs.")
    p.add_argument("--merge-fp16", action="store_true",
                   help="Además del adapter, exportar el modelo merged en fp16 (para servir standalone).")
    # --- Guard set: early stopping por deriva sobre clusters NO-target (anti-olvido) ---
    p.add_argument("--guard-file", type=Path, default=None,
                   help="JSONL de validación con respuestas propias del base sobre clusters no-target "
                        "(guard_eval.jsonl de 11_build_training_groups.py). Si se pasa, se evalúa la "
                        "pérdida cada --eval-steps y se restaura el mejor checkpoint: convierte "
                        "'no olvidar' en una restricción del entrenamiento en vez de un hallazgo "
                        "post-mortem. Default: data/finetune/<exp>/guard_eval.jsonl si existe.")
    p.add_argument("--no-guard", action="store_true", help="No usar guard set aunque exista.")
    p.add_argument("--guard-mode", choices=("select", "monitor"), default="select",
                   help="Qué hace el guard set. 'select' (default): criterio de early stopping y "
                        "load_best_model_at_end. 'monitor': SOLO instrumentación — evalúa y loguea la "
                        "deriva, guarda un checkpoint por evaluación (todos, sin save_total_limit) y "
                        "deja el adapter top-level en la última época. "
                        "Usar 'monitor' cuando el guard NO forma parte del train: su loss sólo puede "
                        "subir al alejarse del base, así que 'select' elige siempre el checkpoint más "
                        "temprano (el mínimo de deriva es no entrenar). Con 'monitor', cada "
                        "trainer/checkpoint-N/ es un adapter PEFT autónomo: se pueden servir todas las "
                        "épocas en paralelo (vllm --lora-modules ep1=... ep2=...) y dejar que el paso "
                        "13 mida cuál conviene, en vez de decidirlo con una métrica degenerada.")
    p.add_argument("--eval-steps", type=int, default=10, help="Cada cuántos pasos evaluar el guard set.")
    p.add_argument("--save-steps", type=int, default=None,
                   help="Sin guard set: guardar un checkpoint cada N steps (todos), para elegir época después.")
    p.add_argument("--logging-steps", type=int, default=10,
                   help="Cada cuántos pasos loguear la train loss. Bajarlo a 1 en corridas cortas "
                        "(datasets chicos = pocas decenas de steps) o la traza queda casi vacía.")
    p.add_argument("--early-stopping-patience", type=int, default=3,
                   help="Evaluaciones sin mejora del guard antes de cortar. 0 = sin early stopping.")
    return p.parse_args()


def _resolve_data(args: argparse.Namespace) -> tuple[Path, str]:
    """Devuelve (path del jsonl de train, nombre del grupo para la carpeta de salida)."""
    if args.data is not None:
        if not args.data.exists():
            raise SystemExit(f"No existe el dataset: {args.data}")
        return args.data, (args.group or args.data.stem)
    if not args.group:
        raise SystemExit("Pasá --group (grupo de 11_build_training_groups.py) o --data <jsonl>.")
    path = FINETUNE_DIR / args.exp / "groups" / f"{args.group}.jsonl"
    if not path.exists():
        raise SystemExit(f"No existe el grupo: {path}. Corré antes 11_build_training_groups.py.")
    return path, args.group


def _load_rows(path: Path) -> list[dict]:
    rows = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
    if not rows:
        raise SystemExit(f"El dataset {path} está vacío.")
    missing = [i for i, r in enumerate(rows) if not r.get("prompt") or not r.get("response")]
    if missing:
        raise SystemExit(f"Filas sin prompt/response en {path}: {missing[:5]} (de {len(rows)}).")
    return rows


def main() -> None:
    args = _parse_args()
    data_path, group = _resolve_data(args)
    out_dir = args.out or (MODELS_OUT_DIR / args.exp / group)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = _load_rows(data_path)
    print(f"[ft] exp={args.exp} group={group}  data={data_path}  filas={len(rows)}  base={args.base_model}")

    # Imports pesados adentro de main: el script se puede --help sin GPU/unsloth instalados.
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import train_on_responses_only
    from datasets import Dataset
    from trl import SFTTrainer, SFTConfig

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,          # QLoRA
        dtype=None,                 # autodetect (bf16 en Ampere+)
    )

    ATTN_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]
    MLP_MODULES = ["gate_proj", "up_proj", "down_proj"]
    if args.target_modules == "attn":
        target_modules = ATTN_MODULES
    elif args.target_modules == "all":
        target_modules = ATTN_MODULES + MLP_MODULES
    else:
        target_modules = [m.strip() for m in args.target_modules.split(",") if m.strip()]
    print(f"[ft] target_modules={target_modules}")

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )

    # --- Renderizado del turno: NO usar apply_chat_template(add_generation_prompt=False) ---
    #
    # BUG que rompió exp_local147: el chat_template que viene con unsloth/Qwen3-4B-Instruct-2507
    # tiene la rama de "thinking" de Qwen3. Para messages=[user, assistant] entra por
    #   loop.index0 (1) > ns.last_query_index (0)  and  loop.last
    # y renderiza el turno del assistant como:
    #   <|im_start|>assistant\n<think>\n\n</think>\n\n{response}<|im_end|>\n
    # Es decir, inyecta un bloque <think> VACÍO antes de cada respuesta. Como
    # train_on_responses_only arranca la pérdida justo después de "<|im_start|>assistant\n", el
    # modelo se entrenó explícitamente para emitir "no razones" y después contestar — de ahí el
    # colapso de longitud (839→295 palabras en el cluster 147) y los <tool_call> espurios al
    # inicio del 16.3% de las generaciones. Además vLLM sirve el template OFICIAL de
    # Qwen/Qwen3-4B-Instruct-2507, que no emite ese bloque: había mismatch train/inference.
    #
    # Se arma el texto explícitamente y se VERIFICA contra lo que vLLM manda en inference
    # (apply_chat_template del turno de usuario con add_generation_prompt=True).
    def _assistant_prefix() -> str:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": "__PROBE__"}],
            tokenize=False, add_generation_prompt=True,
        )

    probe_prefix = _assistant_prefix()
    if "<think>" in probe_prefix:
        raise SystemExit(
            "El prefijo de generación ya contiene <think>: este script asume el modelo "
            "Instruct (no-thinking). Revisá --base-model."
        )

    def _render(prompt: str, response: str) -> str:
        prefix = probe_prefix.replace("__PROBE__", prompt)
        return prefix + response + tokenizer.eos_token + "\n"

    def _to_text(row: dict) -> dict:
        return {"text": _render(row["prompt"], row["response"])}

    dataset = Dataset.from_list(rows).map(_to_text)

    # --- Chequeo de formato (B9): se imprime SIEMPRE, antes de entrenar. ---
    sample = dataset[0]["text"]
    print("\n[ft][formato] texto de entrenamiento renderizado (fila 0, recortado):")
    print("  " + repr(sample[:320]))
    print(f"  [OK] termina en eos: {sample.rstrip().endswith(tokenizer.eos_token)}")
    for tok in ("<think>", "<tool_call>", "<tool_response>"):
        n = sum(1 for r in dataset["text"] if tok in r)
        status = "OK " if n == 0 else "MAL"
        print(f"  [{status}] filas con {tok}: {n}/{len(dataset)}")
    if any("<think>" in r for r in dataset["text"]):
        raise SystemExit(
            "Hay bloques <think> en el texto de entrenamiento. Es el bug que arruinó "
            "exp_local147: el modelo aprende a no razonar. Abortando."
        )

    # --- Guard set (anti-olvido): pérdida sobre respuestas propias del base en clusters no-target.
    guard_path = args.guard_file or (FINETUNE_DIR / args.exp / "guard_eval.jsonl")
    guard_dataset = None
    if not args.no_guard and guard_path.exists():
        guard_rows = [json.loads(l) for l in guard_path.open(encoding="utf-8") if l.strip()]
        if guard_rows:
            guard_dataset = Dataset.from_list(guard_rows).map(_to_text)
            print(f"[ft] guard set: {len(guard_rows)} filas desde {guard_path}")
    if guard_dataset is None:
        print(f"[ft][WARN] sin guard set ({guard_path} no existe o --no-guard). Entrenando a ciegas: "
              f"no hay early stopping por deriva en clusters no-target.")

    eval_kwargs = {}
    callbacks = []
    if guard_dataset is None and args.save_steps:
        # Checkpoints intermedios sin guard (exp246 sft_all: sin esto sólo quedó el de la época 10,
        # sobreentrenado, y no había forma de evaluar una época temprana).
        eval_kwargs = dict(save_strategy="steps", save_steps=args.save_steps, save_total_limit=None)
        print(f"[ft] checkpoint cada {args.save_steps} steps en {out_dir / 'trainer'} (todos se conservan).")
    if guard_dataset is not None:
        eval_kwargs = dict(
            eval_strategy="steps",
            eval_steps=args.eval_steps,
            per_device_eval_batch_size=args.batch_size,
            save_strategy="steps",
            save_steps=args.eval_steps,
        )
        if args.guard_mode == "select":
            eval_kwargs.update(
                save_total_limit=2,
                load_best_model_at_end=True,
                metric_for_best_model="eval_loss",
                greater_is_better=False,
            )
            if args.early_stopping_patience > 0:
                from transformers import EarlyStoppingCallback
                callbacks.append(EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience))
            print("[ft] guard-mode=select: early stopping + load_best_model_at_end por eval_loss del guard.")
        else:
            # save_total_limit=None: se conservan TODOS los checkpoints, uno por evaluación.
            eval_kwargs.update(save_total_limit=None, load_best_model_at_end=False)
            print(f"[ft] guard-mode=monitor: el guard NO selecciona checkpoint. Se guarda uno cada "
                  f"{args.eval_steps} steps en {out_dir / 'trainer'} y el adapter top-level es el final.")

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        eval_dataset=guard_dataset,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        packing=False,
        callbacks=callbacks,
        args=SFTConfig(
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            warmup_ratio=args.warmup_ratio,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            logging_steps=args.logging_steps,
            optim="adamw_8bit",
            lr_scheduler_type="linear",
            seed=args.seed,
            output_dir=str(out_dir / "trainer"),
            report_to="none",
            **eval_kwargs,
        ),
    )

    # Entrenar solo sobre la RESPUESTA (no sobre el prompt) — targets = assistant turn de Qwen.
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )

    stats = trainer.train()
    print(f"[ft] train done. loss final={stats.training_loss:.4f}")
    import torch
    if torch.cuda.is_available():
        peak_res = torch.cuda.max_memory_reserved() / 1024**3
        peak_alloc = torch.cuda.max_memory_allocated() / 1024**3
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"[ft] VRAM pico: allocated={peak_alloc:.2f} GB  reserved={peak_res:.2f} GB  "
              f"/ {total:.2f} GB fisicos"
              + ("  [!] reserved > VRAM fisica: hubo spill a RAM del sistema (WDDM)" if peak_res > total else ""))

    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    print(f"[ft] adapter guardado en {out_dir}")

    if args.merge_fp16:
        merged_dir = out_dir / "merged_fp16"
        model.save_pretrained_merged(str(merged_dir), tokenizer, save_method="merged_16bit")
        print(f"[ft] merged fp16 guardado en {merged_dir}")

    (out_dir / "train_config.json").write_text(json.dumps({
        "exp": args.exp, "group": group, "data": str(data_path), "base_model": args.base_model,
        "n_rows": len(rows), "lora_r": args.lora_r, "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout, "target_modules": target_modules,
        "epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size,
        "grad_accum": args.grad_accum, "seed": args.seed, "max_steps": args.max_steps,
        "max_seq_length": args.max_seq_length, "warmup_ratio": args.warmup_ratio,
        "guard_file": str(guard_path) if guard_dataset is not None else None,
        "guard_mode": args.guard_mode if guard_dataset is not None else None,
        "final_loss": float(stats.training_loss),
        "train_loss_trace": [
            {"step": h["step"], "epoch": h.get("epoch"), "loss": h["loss"]}
            for h in trainer.state.log_history if "loss" in h
        ],
        "guard_loss_trace": [
            {"step": h["step"], "epoch": h.get("epoch"), "eval_loss": h["eval_loss"]}
            for h in trainer.state.log_history if "eval_loss" in h
        ],
    }, indent=2), encoding="utf-8")
    print("[ft] LISTO.")


if __name__ == "__main__":
    main()
