"""Verificador numérico compartido: extrae la respuesta final de una generación (LaTeX \\boxed{}
o, si no hay, el último número del texto) y la compara contra un gold con tolerancia relativa.

Nace de la deduplicación de la misma regex reescrita 4 veces durante el diagnóstico del POC 268
(pass@k del base, pass@k de los sintéticos, auto-grader de scored/*.jsonl). Se centraliza acá
porque el reward de GRPO (`12b_finetune_grpo.py`) la llama en caliente por cada rollout de cada
paso de entrenamiento — no puede vivir duplicada en un notebook de análisis.

Dos calibraciones, porque miden cosas distintas:

1) Contra el LLM-judge (Haiku), sobre los 316 prompts juzgados de poc268_star (102 del cluster 268
   real + 214 de control):
       acuerdo = 87.8%  (22 falsos-positivos del verificador, 12 falsos-negativos, 38 no parseables)
   Queda 3.6 pp por encima del juez, pero el sesgo es estable entre tags (87.8% sobre `base`,
   88.1% sobre `full_mix`), así que los DELTAS entre modelos son confiables aunque el nivel
   absoluto esté levemente inflado. Buena parte del desacuerdo restante es tolerancia de redondeo:
   el juez acepta 6.7 vs 7 (4.3%) y rechaza 169.7 vs 170 (0.2%) — no aplica un criterio fijo.

2) Contra el campo `success` de los base runs, sobre las 9021 generaciones gradables de qwen3-4b:
       acuerdo = 94.0%
   El desacuerdo NO es ruido simétrico: `success` es exact-match y tiene falsos negativos masivos
   donde la respuesta lleva unidades o redondeo (cluster 268: 0.330 vs 0.540 real; cluster 25:
   0.426 vs 1.000, con `\\boxed{77}` contra gold `#### 77`). Por eso las columnas `_real` de
   `all_3_10.parquet` subestiman la accuracy de forma dependiente del cluster, y cualquier
   selección de cluster basada en ellas está sesgada. Donde este verificador queda por DEBAJO
   (olympiadbench 0.475 vs 0.549) las respuestas son simbólicas o de varias partes: eso sigue
   sin resolverse y es trabajo para el juez, no para un match numérico.
No es un sustituto del juez para reportar resultados finales, pero para una señal de refuerzo que
se promedia sobre cientos de rollouts el sesgo se cancela razonablemente: ver
`poc268_resultado_y_diagnostico.md` en memoria.
"""
from __future__ import annotations

import math
import re

# Reemplazado por _boxed_span(), que cuenta llaves; se conserva sólo como referencia del bug.
_BOXED_RE = re.compile(r"boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
_NUM_RE = re.compile(r"-?\d+\.?\d*(?:\s*\\times\s*10\^\{?-?\d+\}?)?(?:[eE]-?\d+)?")
_SCI_RE = re.compile(r"(-?\d+\.?\d*)\s*\\times\s*10\^\{?(-?\d+)\}?")

# --- Limpieza de unidades LaTeX, ANTES de buscar números -------------------------------------
# Sin esto el exponente de la unidad se lee como si fuera la respuesta:
#   \boxed{\Delta S = +1.45\;\text{J K}^{-1}}  ->  -1.0   (el "-1" de K^{-1})
#   \boxed{V_2 \approx 594\ \mathrm{cm}^3}     ->   3.0   (el "3" de cm^3)
# Es un falso negativo y un falso positivo a la vez: la respuesta correcta se pierde, y CUALQUIER
# número escrito con esas unidades matchea un gold igualmente corrupto. En el reward de GRPO eso
# es un canal de reward hacking directo ("contestá cualquier cosa en cm^3").
_UNIT_RE = re.compile(r"\\(?:text|mathrm|operatorname|mathbf|mathit|mathsf)\s*\{[^{}]*\}")
_EXP_RE = re.compile(r"\^\{?[-+]?\d+\}?")
_SUB_RE = re.compile(r"_\{?[-+]?\d+\}?")
# Respuesta simbólica (una fórmula, no un número): \boxed{\Delta S_2 = \frac{7}{2}nR\ln(T_2/T_1)}.
# Un reward de match numérico no puede puntuarla; los "7" y "2" de la fracción no son la respuesta.
_SIMBOLICO_RE = re.compile(r"\\(?:ln|log|frac|sum|int|sqrt|exp)\b")

# --- Fallback cuando NO hay \boxed{} ----------------------------------------------------------
# El modelo base (sin SFT) muchas veces no usa boxed y cierra con "Final Answer: **$117.00**".
# Tomar el último número del texto agarra la prosa que sigue:
#   '### Final Answer: **$117.00**\nYusuf spent $117 after the 25% discount.'  ->  25.0
# Sobre los base runs de qwen3-4b hay 1969 generaciones así (gsm/gsmsymbolic/svamp sobre todo) y
# el fallback viejo fallaba en el 17%: el cluster 254 medía 0.726 cuando su accuracy real es 0.959.
# Por eso se busca la región que sigue al ÚLTIMO marcador de respuesta, se corta en el primer
# salto de línea (la respuesta va antes de la explicación) y se prefiere lo que esté en **negrita**.
# Ojo con la dirección: dentro de un boxed la respuesta válida es la ÚLTIMA (reformulación en otra
# unidad), pero en la región de "Final Answer" es la PRIMERA, porque lo que sigue es prosa.
_ANSWER_MARK_RE = re.compile(r"(?:final\s+answer|answer)\s*(?:is)?\s*[:=]?\s*", re.I)
_BOLD_RE = re.compile(r"\*\*([^*]{1,80})\*\*")


def _boxed_span(gen: str) -> str | None:
    """Contenido del último `\\boxed{...}`, contando llaves.

    `_BOXED_RE` sólo soporta un nivel de anidamiento, así que se le escapaban las respuestas con
    unidades exponenciadas — `\\boxed{-4564.5 \\, \\mathrm{kJ \\, mol^{-1}}}` tiene `{-1}` dentro de
    `\\mathrm{...}` y no matcheaba, cayendo al fallback de texto libre. Es el 0.7-2% de las
    generaciones con boxed, concentrado justo en scibench/matscibench.
    """
    i = gen.rfind("boxed{")
    if i < 0:
        return None
    start = i + len("boxed{")
    depth = 1
    for j in range(start, len(gen)):
        if gen[j] == "{":
            depth += 1
        elif gen[j] == "}":
            depth -= 1
            if depth == 0:
                return gen[start:j]
    return None


def _normalizar(src: str) -> str:
    """Barre unidades y sub/superíndices LaTeX, normalizando antes la notación científica."""
    # El exponente de la notación científica SÍ es parte del valor, a diferencia del de una unidad,
    # así que se normaliza a 1.098e6 ANTES de barrer los exponentes sueltos.
    src = _SCI_RE.sub(lambda m: f"{m.group(1)}e{m.group(2)}", src)
    src = _UNIT_RE.sub(" ", src)   # \text{J K}, \mathrm{cm} ...
    src = _EXP_RE.sub(" ", src)    # ^{-1}, ^3 que hayan quedado sueltos
    src = _SUB_RE.sub(" ", src)    # V_2, T_1 — el subíndice no es la respuesta
    return src.replace("\\,", "").replace("~", " ").replace(",", "")


def _floats(src: str) -> list[float]:
    out = []
    for token in _NUM_RE.findall(src):
        try:
            out.append(float(re.sub(r"[^\d.eE+-]", "", token)))
        except ValueError:
            continue
    return out


def _valor_final_answer(gen: str) -> float | None:
    """Primer número de la región que sigue al último marcador de respuesta, o None."""
    tail = gen[-700:]
    marca = None
    for marca in _ANSWER_MARK_RE.finditer(tail):
        pass
    if marca is None:
        return None
    region = tail[marca.end():marca.end() + 140]
    if _SIMBOLICO_RE.search(region):
        return None
    cabeza = region.split("\n")[0] or region[:40]
    for cand in _BOLD_RE.findall(cabeza) or [cabeza]:
        vals = _floats(_normalizar(cand))
        if vals:
            return vals[0]
    vals = _floats(_normalizar(region))
    return vals[0] if vals else None


def extract_number(gen: str, *, require_boxed: bool = False) -> float | None:
    """Última respuesta numérica de una generación.

    Prioriza el contenido de un `\\boxed{...}` (formato que el teacher y, tras SFT/STaR, el
    propio modelo usan como respuesta final); si no hay boxed, cae al último número del texto
    completo (heurística más débil, usada solo para auto-grading exploratorio).
    `require_boxed=True` para el reward de RL: sin boxed no hay respuesta, reward=0 en vez de
    adivinar sobre el texto libre — evita premiar prosa que menciona números sin concluir nada
    (ver hallazgo de exp_local147 y del POC 268: "Verification" vestigial que no correlaciona
    con acierto).
    """
    vals = extract_numbers(gen, require_boxed=require_boxed)
    return vals[-1] if vals else None


def extract_numbers(gen: str, *, require_boxed: bool = False) -> list[float]:
    """Todos los valores numéricos del boxed final, en orden de aparición.

    El teacher a veces da la MISMA respuesta en dos unidades dentro del mismo boxed:
        \\boxed{P_2 \\approx 5.79 \\times 10^6\\ \\text{Pa} \\approx 57.2\\ \\text{atm}}
    `extract_number` devuelve la última (convención histórica del pipeline), pero para el reward
    de RL conviene aceptar cualquiera: si el gold quedó en atm y el rollout contesta en Pa, la
    respuesta es correcta y marcarla 0 es un falso negativo que el modelo no puede corregir.
    """
    src = _boxed_span(gen)
    if src is None:
        if require_boxed:
            return []
        # Sin boxed: primero el marcador de respuesta explícito, y sólo si no hay, el texto libre.
        valor = _valor_final_answer(gen)
        if valor is not None:
            return [valor]
        src = gen[-400:]
    # El teacher a veces deja la cadena de cálculo entera adentro del boxed:
    #   \boxed{\Delta G = nRT\ln(p_2/p_1) = (12.264\ J)(-2.14315) = -26.3\ J}
    # Los factores intermedios NO son respuestas válidas, así que nos quedamos solo con lo que
    # sigue al último "=". Las reformulaciones en otra unidad no usan "=" sino \approx o
    # paréntesis (`1.098e6 Pa (1098 kPa)`), así que sobreviven al corte.
    if "=" in src:
        src = src.rsplit("=", 1)[1]
    # Si después del último "=" todavía hay un operador simbólico, la respuesta es una fórmula,
    # no un número: no se puede puntuar con match numérico.
    if _SIMBOLICO_RE.search(src):
        return []
    return _floats(_normalizar(src))


def numeric_match(candidate: float | None, gold: float | None, *, tol: float = 0.02,
                  scale_free: bool = False) -> bool:
    """Coincidencia con tolerancia relativa (2% default: el mismo umbral usado en todo el POC).

    `scale_free=True` acepta además que difieran en una potencia de 10 exacta. El gold de scibench
    viene en una unidad escalada que el prompt NO dice ('5.0' para 5.0e-6 C/m, '4.1' para 4125 J,
    '0.38' para 38.4 %): el match estricto marca como error respuestas correctas — 35 de los 49
    "fallos" del cluster 250 en base_regen. Es una cota optimista (también aceptaría un error de
    magnitud genuino), por eso es opt-in y no toca la recompensa de GRPO existente.
    """
    if candidate is None or gold is None:
        return False
    if gold == 0:
        return abs(candidate) < 1e-9
    if abs(candidate - gold) / abs(gold) <= tol:
        return True
    if scale_free and candidate != 0:
        k = round(math.log10(abs(candidate / gold)))
        return k != 0 and abs(candidate / 10.0 ** k - gold) / abs(gold) <= tol
    return False


def numeric_match_any(candidate: float | None, golds, *, tol: float = 0.02,
                      scale_free: bool = False) -> bool:
    """Como `numeric_match` pero contra una lista de golds aceptables (`gold_accept`).

    Acepta un escalar o None para poder llamarla sobre filas viejas sin `gold_accept`.
    """
    if golds is None:
        return False
    if not isinstance(golds, (list, tuple)):
        golds = [golds]
    return any(numeric_match(candidate, g, tol=tol, scale_free=scale_free) for g in golds)


def gold_from_reference(reference: str | None) -> float | None:
    """Parsea el gold de los eval files del pipeline.

    Cubre los tres formatos que conviven en los eval sets, no sólo el de scibench:

        scibench/matscibench  'Answer in latex: +3.03\\nAnswer as a number: +3.03'
        gsm / gsmsymbolic     '...leaving x=10. This means Chen gets 10 yards.\\n#### 10'
        sueltos               '568', '-0.8', '$2.29 \\times 10^{-3}$'

    Con sólo 'Answer as a number' y sin aceptar el '+' inicial se perdía el gold de 17 de los 102
    prompts del cluster 268 y de los 139 prompts gsm del test_nontarget — es decir, el control de
    regresión quedaba entero sin corregir (214/214 sin gold) y una caída fuera del target era
    invisible. Devolver None ahí no es neutro: el prompt se descarta del denominador.
    """
    if not reference:
        return None
    for pat in (r"Answer as a number:\s*([+-]?[\d.]+(?:[eE][+-]?\d+)?)",
                r"####\s*([+-]?[\d.,]+)"):
        m = re.search(pat, reference)
        if m:
            try:
                return float(m.group(1).replace(",", ""))
            except ValueError:
                return None
    # Referencia que es sólo el valor, con o sin LaTeX alrededor.
    bare = _SCI_RE.sub(lambda m: f"{m.group(1)}e{m.group(2)}", reference.strip())
    bare = bare.replace("$", "").replace("\\,", "").replace("~", "").strip()
    try:
        return float(bare)
    except ValueError:
        return None


# =============================================================================================
# Verificación CON UNIDADES contra el gold estructurado (src/data/gold/gold_all.jsonl, script 26)
# =============================================================================================
# Reemplaza a la tolerancia a 10^n (`scale_free`) donde hay gold estructurado: en vez de aceptar
# cualquier potencia de 10 (que en el cluster 246 dio por bueno 52.4 K contra 524 K, un error de
# división real), se lee la unidad que escribió el modelo y se convierte a la del gold.
from .units import clean_unit, convert, plain_float, unit_prefix  # noqa: E402

_NUM_CAND = re.compile(
    r"[-+−]?(?:\d[\d,]*\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
    r"(?:\s*(?:\\times|×|\\cdot)\s*10\s*\^\s*\{?\s*[-+−]?\d+\s*\}?)?"
)
_SEP_FINAL = re.compile(r"=|\\approx|≈|\\simeq|\\sim(?![a-z])")


def _boxed_con_fin(gen: str) -> tuple[str, int] | None:
    """Como `_boxed_span` pero devuelve también dónde termina el boxed, para leer una unidad escrita
    afuera: el modelo a veces cierra con `\\boxed{52.4} \\text{K}`."""
    i = gen.rfind("boxed{")
    if i < 0:
        return None
    depth, j = 1, i + len("boxed{")
    while j < len(gen):
        depth += {"{": 1, "}": -1}.get(gen[j], 0)
        if depth == 0:
            return gen[i + len("boxed{"):j], j + 1
        j += 1
    return None


def _numero(raw: str) -> float | None:
    t = raw.replace("−", "-").replace(" ", "")
    m = re.fullmatch(r"(.+?)(?:\\times|×|\\cdot)10\^\{?([-+]?\d+)\}?", t)
    if m:
        base = plain_float(m.group(1))
        if base is None:
            return None
        try:
            return base * 10.0 ** int(m.group(2))
        except OverflowError:  # exponente absurdo (p. ej. 10^{400}): respuesta degenerada
            return None
    return plain_float(t)


def extract_value_unit(gen: str) -> tuple[float | None, str | None]:
    """(valor final, unidad que escribió el modelo) del último \\boxed{}. La unidad ya limpia
    (`units.clean_unit`), '' si el modelo no puso unidad. Sin boxed: cae a `extract_number` y la
    unidad queda None (desconocida)."""
    b = _boxed_con_fin(gen)
    if b is None:
        return extract_number(gen), None
    contenido, fin = b
    seg = _SEP_FINAL.split(contenido)[-1]
    if _SIMBOLICO_RE.search(seg):
        return None, None
    m = _NUM_CAND.search(seg)
    if not m:
        return None, None
    valor = _numero(m.group(0))
    if valor is None:
        return None, None
    resto = seg[m.end():]
    if not resto.strip():  # unidad escrita después del boxed, en la misma línea
        resto = gen[fin:fin + 80].split("\n")[0]
        resto = re.sub(r"\\[\]\)]|\$|\*|[.,;:]+\s*$", " ", resto)
    unidad, exp = clean_unit(resto)
    return valor * 10 ** exp, (unit_prefix(unidad) if unidad else "")


_TOL_CIFRAS_MAX = 0.05


def tol_por_cifras(gold_text: str | None, tol: float = 0.02) -> float:
    """Tolerancia relativa que respeta las cifras con que viene escrito el gold.

    Los golds de scibench son las respuestas de Atkins redondeadas a 1-2 cifras ('11', '0.11', '7',
    '-17'): 11.42 contra '11' es correcto (difiere 3.8%) pero el 2% fijo lo rechazaba. Se acepta medio
    dígito del último lugar escrito ('11' -> ±0.5, '0.11' -> ±0.005), con techo de 5% para que un gold
    de una sola cifra ('7', '300') no acepte cualquier cosa. Nunca baja de `tol`."""
    if not gold_text:
        return tol
    t = gold_text.strip().lstrip("+-−").replace(",", "")
    m = re.fullmatch(r"(\d*)(?:\.(\d*))?", t)
    if not m or not t or not any(ch in "123456789" for ch in t):
        return tol
    valor = float(t)
    medio = 0.5 * 10.0 ** (-len(m.group(2) or ""))
    return max(tol, min(medio / valor, _TOL_CIFRAS_MAX))


def check_with_unit(gen: str, gold_base: float | None, gold_unit: str | None, *, tol: float = 0.02,
                    gold_mantissa: float | None = None, gold_text: str | None = None,
                    sign_free: bool = False) -> dict:
    """¿La respuesta final de `gen` es el gold, comparando en la unidad del gold?

    gold_base      valor del gold en `gold_unit` (gold_values_base de gold_all.jsonl, ya con el 10^k)
    gold_unit      unidad base del gold; '' o None = sin dato de unidad (se compara el valor tal cual)
    gold_mantissa  sólo si el PROMPT le dijo al modelo la escala ('(Unit: 10^11 Hz)'): entonces una
                   respuesta sin unidad puede ser la mantisa (5.63 en vez de 5.63e11) y también vale.

    Devuelve {correct, value, unit, value_in_gold_unit, mode}; `mode` dice cómo se comparó:
      same / converted / spectroscopic  la unidad del modelo se llevó a la del gold
      sin_unidad_modelo                 el modelo no escribió unidad: se asume la del gold
      gold_sin_unidad                   el gold no tiene unidad: se compara el valor tal cual
      unidad_ilegible                   no se reconoció la unidad del modelo: se compara tal cual
      incompatible                      dimensiones distintas (otra magnitud): incorrecta
      sin_respuesta                     no hay valor numérico final

    gold_text      el gold tal como viene en la fuente ('11', '0.11'): ensancha la tolerancia a medio
                   dígito del último lugar escrito (`tol_por_cifras`). None = tolerancia fija `tol`.
    sign_free      el signo depende de la convención ('work done by the gas'): se acepta ±.
    """
    tol = tol_por_cifras(gold_text, tol)
    valor, unidad = extract_value_unit(gen)
    out = {"correct": False, "value": valor, "unit": unidad, "value_in_gold_unit": None, "mode": None}
    if valor is None or gold_base is None:
        out["mode"] = "sin_respuesta" if valor is None else "gold_no_numerico"
        return out
    candidatos = []
    if not gold_unit:
        out["mode"] = "gold_sin_unidad"
        candidatos = [valor] + ([valor / 100] if unidad == "%" else [])
    elif not unidad:
        out["mode"] = "sin_unidad_modelo"
        candidatos = [valor]
    else:
        conv, modo = convert(valor, unidad, gold_unit)
        if modo == "unparsed":
            out["mode"] = "unidad_ilegible"
            candidatos = [valor]
        elif conv is None:
            out["mode"] = "incompatible"
            return out
        else:
            out["mode"] = modo
            candidatos = [conv]
    out["value_in_gold_unit"] = candidatos[0]
    if sign_free:
        candidatos += [-c for c in candidatos]
    out["correct"] = any(numeric_match(c, gold_base, tol=tol) for c in candidatos)
    if not out["correct"] and gold_mantissa is not None and not unidad:
        out["correct"] = any(numeric_match(v, gold_mantissa, tol=tol)
                             for v in ([valor, -valor] if sign_free else [valor]))
        out["mode"] += "+mantisa" if out["correct"] else ""
    return out
