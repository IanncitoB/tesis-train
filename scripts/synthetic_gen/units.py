"""Unidades físicas para el verificador: limpieza de strings LaTeX y conversión dimensional.

Nace de la auditoría del cluster 246 (data/finetune/base_regen/judged/audit_246.jsonl): con el gold sin
unidad, ni el verificador ni el juez podían distinguir un cambio de unidad de un error de cuenta
(52.4 K contra 524 K es un error; 1070 kJ/mol contra "1.07" en 10^3 kJ/mol no lo es). Con la unidad
recuperada del benchmark original (src/data/gold/gold_all.jsonl, script 26) la comparación es
determinista: se lee la unidad que escribió el modelo, se convierte a la del gold y se compara.

Lo comparten `26_build_gold_dataset.py` (limpia la unidad del gold) y `verify.check_with_unit` (lee y
convierte la del modelo), para que las dos puntas parseen exactamente igual.

Conversiones soportadas:
  * Mismas dimensiones: prefijos SI (Hz -> GHz, m -> pm, J -> kJ) y unidades con factor fijo
    (eV, cal, atm, bar, Torr, L, Å, D, min, h, ft, °...). Un sistema mínimo de 8 dimensiones.
  * Equivalencia espectroscópica (fisicoquímica estilo Atkins): frecuencia <-> número de onda <->
    energía por partícula <-> energía molar, vía h, c y N_A. Sin esto, una respuesta correcta en Hz
    para un gold en cm^-1 se marca mal.
  * °C no se convierte (es una escala con offset, no un factor): sólo matchea contra °C.
"""
from __future__ import annotations

import math
import re

# --- Limpieza (movida tal cual desde 26_build_gold_dataset.py) ---------------------------------
_EXP_LEAD = re.compile(r"^(?:\\times|×)?\s*10\s*\^\s*\{?\s*([-+−]?\d+)\s*\}?\s*")


def clean_unit(raw) -> tuple[str | None, int]:
    """'$10^3 \\mathrm{~kJ} \\mathrm{~mol}^{-1}$' -> ('kJ mol^-1', 3). None si no hay dato de unidad."""
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return None, 0
    s = str(raw).strip()
    if s == "":
        return "", 0
    if s == "$":  # scibench/diff: problemas de préstamos e intereses, el gold está en dólares
        return "USD", 0
    s = s.replace("\\$", "USD")
    s = s.strip("$").strip()
    # Primero los exponentes ('mol^{-1}' -> 'mol^-1'): si no, un \mathrm{} con llaves adentro
    # ('\mathrm{J · mol^{-1}}') no se reconoce y queda la unidad entera ilegible.
    s = re.sub(r"\^\s*\{\s*([-+]?\d+)\s*\}", r"^\1", s)
    for _ in range(3):
        s = re.sub(r"\\(?:mathrm|text|operatorname|mathit|rm)\s*\{\s*~?\s*([^{}]*)\}", r"\1", s)
    s = s.replace("~", " ").replace("\\,", " ").replace("\\;", " ").replace("\\ ", " ")
    s = s.replace("\\left", "").replace("\\right", "").replace("\\cdot", "·").replace("\\%", "%")
    s = re.sub(r"\^\s*\{?\s*\\circ\s*\}?", "°", s).replace("\\circ", "°")
    s = s.replace("\\mu", "µ").replace("\\Omega", "Ω").replace("\\AA", "Å").replace("−", "-")
    s = re.sub(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"\1/\2", s)
    s = re.sub(r"\^\s*\{\s*([-+]?\d+)\s*\}", r"^\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    # '° C' (scibench lo escribe con espacio) se leía como grado de ángulo × coulomb: incompatible con °C
    s = re.sub(r"°\s+C\b", "°C", s)
    exp = 0
    m = _EXP_LEAD.match(s)
    if m:
        exp = int(m.group(1).replace("−", "-"))
        s = s[m.end():].strip()
    return s, exp


def plain_float(s: str) -> float | None:
    t = s.strip().strip("$").strip().replace("−", "-").replace("\\!", "")
    if re.fullmatch(r"[-+]?\d{1,3}(,\d{3})+(\.\d+)?", t):
        t = t.replace(",", "")
    m = re.fullmatch(r"([-+]?\d*\.?\d+)\s*(?:\\times|×|\\cdot)\s*10\s*\^\s*\{?\s*([-+]?\d+)\s*\}?", t)
    if m:
        return float(m.group(1)) * 10 ** int(m.group(2))
    try:
        return float(t)
    except ValueError:
        return None


# --- Sistema dimensional mínimo -----------------------------------------------------------------
# Orden: longitud, masa, tiempo, corriente, temperatura, cantidad, ángulo, dinero.
def _d(L=0, M=0, T=0, I=0, K=0, N=0, ang=0, usd=0) -> tuple:  # noqa: E741
    return (L, M, T, I, K, N, ang, usd)


_ENERGIA = _d(L=2, M=1, T=-2)
_PRESION = _d(L=-1, M=1, T=-2)
UNITS: dict[str, tuple[float, tuple]] = {
    "m": (1.0, _d(L=1)), "g": (1e-3, _d(M=1)), "s": (1.0, _d(T=1)), "A": (1.0, _d(I=1)),
    "K": (1.0, _d(K=1)), "mol": (1.0, _d(N=1)),
    "J": (1.0, _ENERGIA), "eV": (1.602176634e-19, _ENERGIA), "cal": (4.184, _ENERGIA),
    "erg": (1e-7, _ENERGIA), "Wh": (3600.0, _ENERGIA),
    "N": (1.0, _d(L=1, M=1, T=-2)), "dyn": (1e-5, _d(L=1, M=1, T=-2)),
    "Pa": (1.0, _PRESION), "atm": (101325.0, _PRESION), "bar": (1e5, _PRESION),
    "Torr": (133.322368, _PRESION), "torr": (133.322368, _PRESION), "mmHg": (133.322387, _PRESION),
    "psi": (6894.757, _PRESION),
    "W": (1.0, _d(L=2, M=1, T=-3)), "Hz": (1.0, _d(T=-1)), "C": (1.0, _d(T=1, I=1)),
    "V": (1.0, _d(L=2, M=1, T=-3, I=-1)), "Ω": (1.0, _d(L=2, M=1, T=-3, I=-2)),
    "ohm": (1.0, _d(L=2, M=1, T=-3, I=-2)), "F": (1.0, _d(L=-2, M=-1, T=4, I=2)),
    "T": (1.0, _d(M=1, T=-2, I=-1)), "G": (1e-4, _d(M=1, T=-2, I=-1)),
    "L": (1e-3, _d(L=3)), "l": (1e-3, _d(L=3)), "Å": (1e-10, _d(L=1)),
    "D": (3.33564e-30, _d(L=1, T=1, I=1)),
    "min": (60.0, _d(T=1)), "h": (3600.0, _d(T=1)), "hr": (3600.0, _d(T=1)),
    "yr": (3.15576e7, _d(T=1)), "year": (3.15576e7, _d(T=1)), "day": (86400.0, _d(T=1)),
    "ft": (0.3048, _d(L=1)), "in": (0.0254, _d(L=1)), "mi": (1609.344, _d(L=1)),
    "lb": (0.45359237, _d(M=1)), "amu": (1.66053906660e-27, _d(M=1)), "Da": (1.66053906660e-27, _d(M=1)),
    "°": (math.pi / 180, _d(ang=1)), "rad": (1.0, _d(ang=1)), "%": (0.01, _d()), "USD": (1.0, _d(usd=1)),
    "°C": (1.0, _d(K=1, usd=99)),  # escala con offset: dimensión propia para que no convierta a K
}
PREFIXES = {"Y": 1e24, "Z": 1e21, "E": 1e18, "P": 1e15, "T": 1e12, "G": 1e9, "M": 1e6, "k": 1e3,
            "h": 1e2, "da": 1e1, "d": 1e-1, "c": 1e-2, "m": 1e-3, "µ": 1e-6, "μ": 1e-6, "u": 1e-6,
            "n": 1e-9, "p": 1e-12, "f": 1e-15, "a": 1e-18}
_TOKEN = re.compile(r"(°C|[A-Za-zµμΩÅ°%]+)\s*(?:\^\s*\(?\s*([-+]?\d+)\s*\)?)?")


def _symbol(sym: str) -> tuple[float, tuple] | None:
    if sym in UNITS:
        return UNITS[sym]
    for plen in (2, 1):  # 'da' antes que 'd'
        pre, base = sym[:plen], sym[plen:]
        if pre in PREFIXES and base in UNITS and base not in ("°", "%", "USD", "°C"):
            f, dims = UNITS[base]
            return PREFIXES[pre] * f, dims
    return None


def parse_unit(s: str | None) -> tuple[float, tuple] | None:
    """'kJ mol^-1' / 'kJ/mol' / 'J K^-1 mol^-1' / 'm/s' -> (factor a SI, dimensiones). '' -> adimensional.
    None si algún símbolo no se reconoce (no se adivina)."""
    if s is None:
        return None
    t = s.replace("·", " ").replace("*", " ").replace("\\cdot", " ").replace("per ", "/ ")
    t = (t.replace("⁻¹", "^-1").replace("⁻²", "^-2").replace("⁻³", "^-3")
          .replace("²", "^2").replace("³", "^3"))
    t = re.sub(r"\s+", " ", t).strip()
    if t == "":
        return 1.0, _d()
    factor, dims = 1.0, [0] * 8
    for k, part in enumerate(t.split("/")):
        part = part.replace("(", " ").replace(")", " ")
        resto = _TOKEN.sub("", part).strip()
        if resto and not re.fullmatch(r"[\s.]*", resto):
            # Quedó algo que no es unidad: palabras, signos raros o NÚMEROS sueltos. Los números son la
            # reformulación del valor en otra unidad ('m (1.284 Å)'): aceptarlos leía 'm·Å', un área.
            return None
        for sym, e in _TOKEN.findall(part):
            r = _symbol(sym)
            if r is None:
                return None
            e = int(e) if e else 1
            if k > 0:  # todo lo que va después de una '/' divide
                e = -e
            factor *= r[0] ** e
            dims = [a + b * e for a, b in zip(dims, r[1])]
    return factor, tuple(dims)


def unit_prefix(s: str) -> str:
    """El tramo inicial más largo de `s` que se lee como unidad: 'm/s \\quad (rounded to 3 s.f.)' -> 'm/s',
    'K . . . .' (cola de un loop) -> 'K'. Si ningún tramo es unidad, devuelve `s` tal cual."""
    toks = re.sub(r"\\q?quad|[,;]", " ", s).split()
    for n in range(len(toks), 0, -1):
        cand = " ".join(toks[:n]).strip(" .()")
        if cand and parse_unit(cand) is not None:
            return cand
    return s


# --- Equivalencia espectroscópica ----------------------------------------------------------------
_H, _C, _NA = 6.62607015e-34, 2.99792458e8, 6.02214076e23
_A_ENERGIA = {  # dims -> función que lleva un valor en SI a energía por partícula (J)
    _d(T=-1): lambda v: v * _H,                 # frecuencia
    _d(L=-1): lambda v: v * _H * _C,            # número de onda
    _ENERGIA: lambda v: v,                      # energía por partícula
    _d(L=2, M=1, T=-2, N=-1): lambda v: v / _NA,  # energía molar
}
_DE_ENERGIA = {
    _d(T=-1): lambda e: e / _H,
    _d(L=-1): lambda e: e / (_H * _C),
    _ENERGIA: lambda e: e,
    _d(L=2, M=1, T=-2, N=-1): lambda e: e * _NA,
}


def convert(value: float, from_unit: str, to_unit: str) -> tuple[float | None, str]:
    """Lleva `value` de `from_unit` a `to_unit`. Devuelve (valor, modo) con modo en
    'same' | 'converted' | 'spectroscopic' | 'unparsed' | 'incompatible'."""
    a, b = parse_unit(from_unit), parse_unit(to_unit)
    if a is None or b is None:
        return None, "unparsed"
    (fa, da), (fb, db) = a, b
    if da == db:
        return value * fa / fb, "same" if math.isclose(fa, fb) else "converted"
    if da in _A_ENERGIA and db in _DE_ENERGIA:
        return _DE_ENERGIA[db](_A_ENERGIA[da](value * fa)) / fb, "spectroscopic"
    return None, "incompatible"
