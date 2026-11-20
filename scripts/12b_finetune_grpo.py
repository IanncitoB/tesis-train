"""GRPO (RL con recompensa verificable) de Qwen3-4B con Unsloth, sobre prompts con respuesta
numérica gold — alternativa a `12_finetune_unsloth.py` (SFT/STaR) para el mismo cluster.

Motivación (ver `poc268_resultado_y_diagnostico.md` en memoria): tanto la destilación SFT del
teacher como STaR sobre trazas fijas del propio base treparon a lo sumo al techo de UNA muestra
aceptada por problema. El pass@8 del base mostró una banda del 41% de los sintéticos (89/217,
confidence="corroborated") donde el modelo acierta 1-7 de cada 8 intentos: hay señal, pero SFT solo
puede consolidar una traza congelada por vez. GRPO, en cambio, muestrea k rollouts por prompt en
CADA paso, calcula una recompensa verificable (¿el número final matchea el gold?) y refuerza
online los caminos que sí llegan — exactamente la señal que un solo pase de SFT/STaR no reutiliza.

Dataset: `11_build_training_groups.py`/`12_finetune_unsloth.py` no aplican acá (esperan pares
prompt→response fijos). Este script consume `{prompt, gold}` directo — ver
`data/finetune/<exp>/rl_prompts.jsonl` (armado por un script de análisis puntual, no versionado en
el pipeline principal: reusa 217 sintéticos ya filtrados por el gate de dominio del cluster + la
respuesta de Sonnet ya generada como gold, cruzada contra pass@8 del base para descartar etiquetas
sin corroboración independiente — cero llamadas nuevas a Claude).

Recompensa (deliberadamente SIN ningún término de formato/estilo más allá de "¿hay una respuesta
parseable?"): el diagnóstico de SFT encontró que la sección "Verification" que el modelo copió del
teacher es vestigial (36.2% de acierto con ella vs 33.3% sin ella) — premiarla en RL sería
Goodhart puro, el modelo aprendería a simular verificación sin verificar de verdad.
    accuracy_reward = 1.0 si \\boxed{...} matchea el gold (tolerancia 2%), si no 0.0
    format_reward   = 0.1 si hay un \\boxed{...} parseable (evita el colapso "nunca contesto"),
                       0.0 si no. Nunca por sí solo alcanza para superar a una respuesta correcta.

Corre en una instancia GPU (misma que 12_finetune_unsloth.py). Requiere `requirements-train.txt`
con `trl>=0.15.0` (GRPOTrainer) — ver ese archivo. `--use-vllm` acelera la generación de rollouts
colocando un engine vLLM en el mismo proceso (extra: instalar `vllm` en el venv de training); sin
el flag, generación estándar de HF, más lenta pero sin dependencias nuevas.

Uso (desde limpio/, en la GPU):
    python src/scripts/12b_finetune_grpo.py --exp poc268_rl \
        --prompts data/finetune/poc268_rl/rl_prompts.jsonl \
        --heldout data/finetune/poc268_rl/rl_heldout.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent  # .../src/scripts
sys.path.insert(0, str(ROOT))

from synthetic_gen.verify import check_with_unit, extract_number, numeric_match_any  # noqa: E402

FINETUNE_DIR = Path("data/finetune")
MODELS_OUT_DIR = Path("models/finetuned")
DEFAULT_BASE_MODEL = "unsloth/Qwen3-4B-Instruct-2507"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exp", required=True, help="Experimento (subcarpeta bajo data/finetune/ y models/finetuned/).")
    p.add_argument("--prompts", type=Path, default=None,
                   help="JSONL de train: {prompt, gold, ...}. Default: data/finetune/<exp>/rl_prompts.jsonl.")
    p.add_argument("--heldout", type=Path, default=None,
                   help="JSONL de eval (mismo esquema) para trackear reward durante el entrenamiento. "
                        "Default: data/finetune/<exp>/rl_heldout.jsonl (opcional: si no existe, sin eval).")
    p.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    p.add_argument("--out", type=Path, default=None, help="Default: models/finetuned/<exp>/grpo.")
    # --- Hiperparámetros GRPO ---
    p.add_argument("--num-generations", type=int, default=8,
                   help="Rollouts por prompt en cada paso (k del pass@k). Default 8: es el mismo k "
                        "con el que se midió pass@8=0.671 y la banda 'corroborated' del dataset — "
                        "consistencia entre cómo se armó la data y cómo se entrena.")
    p.add_argument("--max-prompt-length", type=int, default=768)
    p.add_argument("--max-completion-length", type=int, default=2048,
                   help="Mismo tope que 13_compare_finetunes.py --max-tokens, para que el "
                        "truncamiento en train y en eval sea comparable.")
    p.add_argument("--temperature", type=float, default=1.0,
                   help="Mismo valor usado para muestrear el pass@8 que definió esta data.")
    p.add_argument("--lr", type=float, default=1e-6,
                   help="GRPO es mucho más sensible que SFT: 1e-6, no 2e-4 (ese LR es del "
                        "12_finetune_unsloth.py, para SFT/STaR — usarlo acá diverge).")
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--batch-size", type=int, default=1,
                   help="per_device_train_batch_size. OJO: en trl>=0.18 se cuenta en COMPLETIONS "
                        "(rollouts), no en prompts. Es el chunk del forward de loss y de los logps "
                        "de referencia: con 12 GB dejar en 1.")
    p.add_argument("--grad-accum", type=int, default=8,
                   help="steps_per_generation. generation_batch_size = batch_size * grad_accum, y ESE "
                        "es el numero de secuencias que generan en paralelo (una sola llamada a "
                        ".generate()) => manda el pico de KV cache. Debe ser multiplo de "
                        "--num-generations. Qwen3-4B: ~144 KiB de KV por token, o sea "
                        "generation_batch_size * (prompt+completion) * 144 KiB.")
    p.add_argument("--eval-batch-size", type=int, default=None,
                   help="per_device_eval_batch_size. trl exige que sea multiplo de --num-generations, "
                        "por eso NO puede copiar a --batch-size=1. Default: --num-generations.")
    p.add_argument("--save-steps", type=int, default=25,
                   help="Guardar checkpoint cada N pasos. Una corrida GRPO en esta GPU dura horas: "
                        "sin esto, un OOM a mitad de camino se lleva todo.")
    p.add_argument("--save-total-limit", type=int, default=3,
                   help="Checkpoints a conservar (0 = todos). Con el default solo sobreviven los "
                        "ultimos 3: para evaluar la trayectoria por epoca (overfit) pasar 0.")
    p.add_argument("--beta", type=float, default=0.04, help="Peso de la penalización KL contra el modelo de referencia.")
    p.add_argument("--mask-truncated-completions", action="store_true",
                   help="Excluir del loss los rollouts cortados por --max-completion-length (DAPO, "
                        "2503.14476). Siguen contando como reward 0 en la media/std del grupo, pero "
                        "sus tokens no se empujan hacia abajo. Sin esto, un rollout que se quedó sin "
                        "presupuesto se castiga igual que uno que razonó mal, y la ventaja termina "
                        "midiendo largo en vez de correctitud — el mismo Goodhart que este script "
                        "evita en la reward. Mirar completions/clipped_ratio para decidir.")
    p.add_argument("--format-reward-weight", type=float, default=0.1)
    # --- LoRA (mismos defaults conceptuales que 12_finetune_unsloth.py) ---
    p.add_argument("--max-seq-length", type=int, default=4096)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.0)
    p.add_argument("--target-modules", default="all",
                   help="'attn', 'all' (attn+MLP) o lista separada por comas. A diferencia del SFT, "
                        "acá mover la entropía leída por el predictor NO es Goodhart (13_compare_"
                        "finetunes.py sigue siendo secundario; el juez LLM manda) — default 'all'.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--use-vllm", action="store_true",
                   help="Colocar un engine vLLM para generar rollouts más rápido (requiere `vllm` "
                        "instalado en el venv de training). Sin esto, generación estándar de HF.")
    p.add_argument("--no-eval", action="store_true",
                   help="No evaluar durante el entrenamiento aunque exista el held-out. RECOMENDADO "
                        "en GPU chica: cada eval regenera len(heldout) * --num-generations rollouts "
                        "completos (con 10 prompts y k=8 son ~160k tokens, ~40 min), y a --eval-steps "
                        "10 eso mas que duplica la corrida. Puntuar los checkpoints despues con "
                        "13_compare_finetunes.py.")
    p.add_argument("--eval-steps", type=int, default=50,
                   help="Cada cuantos pasos evaluar el held-out. Default alto a proposito: ver --no-eval.")
    p.add_argument("--log-completions", action="store_true",
                   help="Imprimir algunos rollouts por paso. Imprescindible para diagnosticar "
                        "completions/clipped_ratio alto: distingue razonamiento largo legitimo de un "
                        "loop de repeticion, que necesitan arreglos opuestos.")
    p.add_argument("--merge-fp16", action="store_true")
    p.add_argument("--resume", action="store_true",
                   help="Retomar desde el ultimo checkpoint-N de <out>/trainer (optimizador, RNG y "
                        "paso incluidos). Para spot o despues de un crash: relanzar con los MISMOS "
                        "argumentos + --resume.")
    return p.parse_args()


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def main() -> None:
    args = _parse_args()
    exp_dir = FINETUNE_DIR / args.exp
    prompts_path = args.prompts or (exp_dir / "rl_prompts.jsonl")
    heldout_path = args.heldout or (exp_dir / "rl_heldout.jsonl")
    out_dir = args.out or (MODELS_OUT_DIR / args.exp / "grpo")
    out_dir.mkdir(parents=True, exist_ok=True)

    if not prompts_path.exists():
        raise SystemExit(f"No existe {prompts_path}.")
    rows = _load_jsonl(prompts_path)
    if not rows:
        raise SystemExit(f"{prompts_path} está vacío.")
    print(f"[grpo] exp={args.exp}  prompts={len(rows)}  base={args.base_model}")

    heldout_rows = [] if args.no_eval else (_load_jsonl(heldout_path) if heldout_path.exists() else [])
    print(f"[grpo] held-out para eval: {len(heldout_rows)}"
          + ("" if heldout_rows else "  (sin eval set — pasá --heldout si querés trackear reward)"))

    # Imports pesados adentro de main: el script se puede --help sin GPU/unsloth instalados.
    from unsloth import FastLanguageModel, PatchFastRL
    PatchFastRL("GRPO", FastLanguageModel)  # debe correr ANTES de from_pretrained.
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
        fast_inference=args.use_vllm,
        max_lora_rank=args.lora_r if args.use_vllm else None,
        gpu_memory_utilization=0.6 if args.use_vllm else None,
    )

    ATTN_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]
    MLP_MODULES = ["gate_proj", "up_proj", "down_proj"]
    if args.target_modules == "attn":
        target_modules = ATTN_MODULES
    elif args.target_modules == "all":
        target_modules = ATTN_MODULES + MLP_MODULES
    else:
        target_modules = [m.strip() for m in args.target_modules.split(",") if m.strip()]
    print(f"[grpo] target_modules={target_modules}")

    model = FastLanguageModel.get_peft_model(
        model, r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=target_modules, bias="none",
        use_gradient_checkpointing="unsloth", random_state=args.seed,
    )

    # --- Mismo chequeo anti-<think> que 12_finetune_unsloth.py (bug que arruinó exp_local147: un
    # bloque <think> vacío en el prefijo de generación entrena al modelo a "no razonar"). Acá el
    # riesgo es menor porque GRPOTrainer renderiza el prompt con apply_chat_template en cada
    # rollout (mismo mecanismo que usa vLLM en inferencia, sin texto armado a mano), pero se
    # verifica igual: es barato y ya nos mordió una vez.
    probe = tokenizer.apply_chat_template(
        [{"role": "user", "content": "__PROBE__"}], tokenize=False, add_generation_prompt=True,
    )
    if "<think>" in probe:
        raise SystemExit(
            "El prefijo de generación contiene <think>: este script asume el modelo Instruct "
            "(no-thinking). Revisá --base-model."
        )

    def _to_conversational(row: dict) -> dict:
        # gold_accept: todas las reformulaciones de la respuesta que el teacher dio dentro del
        # mismo \boxed{} (p.ej. la misma presión en Pa y en atm). Si el gold quedó en una unidad
        # y el rollout contesta en la otra, la respuesta es correcta; puntuarla 0 sería un falso
        # negativo que el modelo no puede corregir. Filas viejas sin el campo caen al escalar.
        # gold_unit (sintéticos de 30/31): si está, la recompensa compara en la unidad del gold con
        # verify.check_with_unit (convierte Hz->GHz, J->kJ, ...). Sin el campo, verificador viejo.
        return {"prompt": [{"role": "user", "content": row["prompt"]}],
                "gold": [float(g) for g in row.get("gold_accept") or [row["gold"]]],
                "gold_unit": row.get("gold_unit")}

    dataset = Dataset.from_list([_to_conversational(r) for r in rows])
    eval_dataset = Dataset.from_list([_to_conversational(r) for r in heldout_rows]) if heldout_rows else None

    def _completion_text(completion) -> str:
        # TRL entrega cada completion como [{"role": "assistant", "content": "..."}] (formato
        # conversacional, igual que el prompt) o como string plano según el dataset — soportar ambos.
        if isinstance(completion, list):
            return completion[0].get("content", "")
        return completion

    def accuracy_reward(completions, gold, gold_unit=None, **kwargs) -> list[float]:
        out = []
        units = gold_unit or [None] * len(completions)
        for comp, g, u in zip(completions, gold, units):
            text = _completion_text(comp)
            if u is not None:
                # Igual que el camino viejo: sin \boxed{} no hay respuesta, recompensa 0.
                ok = "boxed{" in text and check_with_unit(text, g[0], u)["correct"]
                out.append(1.0 if ok else 0.0)
                continue
            cand = extract_number(text, require_boxed=True)
            out.append(1.0 if numeric_match_any(cand, g) else 0.0)
        return out

    def format_reward(completions, **kwargs) -> list[float]:
        w = args.format_reward_weight
        return [w if extract_number(_completion_text(c), require_boxed=True) is not None else 0.0
                for c in completions]

    # per_device_eval_batch_size tiene DOS restricciones cruzadas:
    #  1. trl exige que sea multiplo de num_generations (grpo_config.py __post_init__).
    #  2. unsloth pisa el valor con per_device_train_batch_size si vale exactamente 8 y el train
    #     batch es menor (UnslothGRPOTrainer.py: `if eval_bsz == 8 and ... < eval_bsz`). Asume que
    #     un 8 es el default de HF y no algo elegido. Con num_generations=8 el valor "correcto"
    #     cae justo en esa heuristica y el eval termina con batch 1 -> rewards.view(-1, 8) revienta.
    eval_bsz = args.eval_batch_size or args.num_generations
    if eval_dataset is not None and eval_bsz == 8 and args.batch_size < 8:
        eval_bsz = 16
        print("[grpo] eval batch 8 -> 16: unsloth pisa el 8 con el train batch y rompe el reshape "
              "por grupos. Si 16 no entra en VRAM, corre con --no-eval.")

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[accuracy_reward, format_reward],
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        args=GRPOConfig(
            output_dir=str(out_dir / "trainer"),
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            num_generations=args.num_generations,
            max_prompt_length=args.max_prompt_length,
            max_completion_length=args.max_completion_length,
            temperature=args.temperature,
            learning_rate=args.lr,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            beta=args.beta,
            mask_truncated_completions=args.mask_truncated_completions,
            optim="adamw_8bit",
            lr_scheduler_type="constant",  # GRPO: sin warmup/decay agresivo, LR ya es muy chico
            logging_steps=1,
            log_completions=args.log_completions,
            num_completions_to_print=2 if args.log_completions else 0,
            seed=args.seed,
            use_vllm=args.use_vllm,
            report_to="none",
            save_strategy="steps",
            save_steps=args.save_steps,
            save_total_limit=args.save_total_limit or None,
            **({"eval_strategy": "steps", "eval_steps": args.eval_steps,
                "per_device_eval_batch_size": eval_bsz}
               if eval_dataset is not None else {}),
        ),
    )

    stats = trainer.train(resume_from_checkpoint=True if args.resume else None)
    print(f"[grpo] train done. loss final={stats.training_loss:.4f}")
    import torch
    if torch.cuda.is_available():
        peak_res = torch.cuda.max_memory_reserved() / 1024**3
        peak_alloc = torch.cuda.max_memory_allocated() / 1024**3
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"[grpo] VRAM pico: allocated={peak_alloc:.2f} GB  reserved={peak_res:.2f} GB  "
              f"/ {total:.2f} GB fisicos"
              + ("  [!] reserved > VRAM fisica: hubo spill a RAM del sistema (WDDM)" if peak_res > total else ""))

    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    print(f"[grpo] adapter guardado en {out_dir}")

    if args.merge_fp16:
        merged_dir = out_dir / "merged_fp16"
        model.save_pretrained_merged(str(merged_dir), tokenizer, save_method="merged_16bit")
        print(f"[grpo] merged fp16 guardado en {merged_dir}")

    (out_dir / "train_config.json").write_text(json.dumps({
        "exp": args.exp, "algo": "GRPO", "base_model": args.base_model,
        "n_prompts": len(rows), "n_heldout": len(heldout_rows),
        "num_generations": args.num_generations, "lora_r": args.lora_r, "lora_alpha": args.lora_alpha,
        "target_modules": target_modules, "lr": args.lr, "epochs": args.epochs,
        "batch_size": args.batch_size, "grad_accum": args.grad_accum, "beta": args.beta,
        "max_completion_length": args.max_completion_length,
        "mask_truncated_completions": args.mask_truncated_completions,
        "format_reward_weight": args.format_reward_weight, "temperature": args.temperature,
        "use_vllm": args.use_vllm, "seed": args.seed, "resume": args.resume,
        "final_loss": float(stats.training_loss),
    }, indent=2), encoding="utf-8")
    print(f"[grpo] LISTO. Servir con: vllm serve {args.base_model} --enable-lora "
          f"--lora-modules grpo={out_dir}")


if __name__ == "__main__":
    main()
