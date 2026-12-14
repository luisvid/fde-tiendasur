"""Motor LLM base de TiendaSur (PE2).

Recibe una consulta de atención al cliente, la pasa a un LLM real (OpenAI por
defecto, Anthropic opcional) y devuelve una salida validada con Pydantic junto
con tokens, costo en USD y latencia en ms.

Uso:
    python src/motor.py                 # corre las 5 consultas de medición
    python src/motor.py --demo-error    # fuerza una salida truncada (error real)
"""

import json
import logging
import os
import re
import sys
import time
from enum import Enum
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError, model_validator

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("motor")

PROVEEDOR = os.getenv("LLM_PROVIDER") or "openai"
MODELO = os.getenv("LLM_MODEL") or {"openai": "gpt-4o-mini", "anthropic": "claude-haiku-5-5"}[PROVEEDOR]
UMBRAL_CONFIANZA = 0.6


# 1. CONTRATO DE DATOS (Historia 1 de la PE1)
class Canal(str, Enum):
    email = "email"
    whatsapp = "whatsapp"


class Categoria(str, Enum):
    estado_pedido = "estado_pedido"
    cambio = "cambio"
    devolucion = "devolucion"
    otra = "otra"


class Entrada(BaseModel):
    consulta: str = Field(min_length=5, max_length=2000)
    id_pedido: str = Field(pattern=r"^A-\d{4}$")
    canal: Canal = Canal.email


class Salida(BaseModel):
    categoria: Categoria
    respuesta_sugerida: str = Field(min_length=20, max_length=1200)
    cita_politica: Optional[str] = Field(default=None, pattern=r"^POL-\d+(\.\d+)*$")
    requiere_humano: bool
    motivo_derivacion: Optional[str] = Field(default=None, max_length=200)
    confianza: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def derivar_si_corresponde(self):
        # Riesgo 1 de la PE1: sin cita de política, baja confianza o fuera de tema, decide un humano.
        sin_cita = self.categoria in (Categoria.cambio, Categoria.devolucion) and not self.cita_politica
        if (sin_cita or self.confianza < UMBRAL_CONFIANZA or self.categoria == Categoria.otra) and not self.requiere_humano:
            raise ValueError("requiere_humano debe ser true (sin cita, confianza baja o categoria otra)")
        if self.requiere_humano and not self.motivo_derivacion:
            raise ValueError("motivo_derivacion es obligatorio cuando requiere_humano es true")
        return self


# 2. PROMPTS COMO PLANTILLAS SEPARADAS
PROMPT_SISTEMA = """Sos el asistente interno del equipo de Atención al Cliente de TiendaSur.
Redactás un borrador de respuesta que un representante revisa antes de enviar.

Reglas:
- Respondé SOLO con un objeto JSON con estas claves: categoria, respuesta_sugerida, cita_politica, requiere_humano, motivo_derivacion, confianza.
- categoria: una de estado_pedido, cambio, devolucion, otra.
- Todavía NO tenés acceso a los documentos de políticas. No inventes plazos (30 o 60 días), montos ni números de sección. cita_politica va siempre en null.
- Si la consulta es de cambio o devolución, requiere_humano = true y motivo_derivacion = "falta cita de política".
- Si la consulta es confusa, ambigua o no es sobre TiendaSur, usá categoria otra o confianza menor a 0.6, con requiere_humano = true y un motivo_derivacion breve.
- requiere_humano = false solo para estado_pedido claro, y entonces motivo_derivacion = null.
- respuesta_sugerida: español rioplatense, cordial, 1 a 3 oraciones, sin prometer nada que dependa de la política.
- confianza: número entre 0 y 1 que refleja qué tan seguro estás de la categoría."""

PROMPT_USUARIO = """Canal: {canal}
Pedido: {id_pedido}
Consulta del cliente: {consulta}"""

PROMPT_CORRECCION = """Tu respuesta anterior no pasó la validación: {errores}
Devolvé de nuevo el JSON completo corrigiendo esos campos."""


# Riesgo 3 de la PE1: enmascarar PII antes de enviar texto a un proveedor externo.
def enmascarar_pii(texto: str) -> str:
    texto = re.sub(r"\b(?:\d[ -]?){13,16}\b", "[TARJETA]", texto)
    return re.sub(r"\b\d{1,2}\.?\d{3}\.?\d{3}\b", "[DNI]", texto)


# 3. LLAMADA AL MODELO, con el proveedor abstraído detrás de una sola firma
class ErrorAPI(Exception):
    def __init__(self, tipo: str, detalle: str):
        super().__init__(f"{tipo}: {detalle}")
        self.tipo, self.detalle = tipo, detalle


def _llamar_openai(sistema: str, usuario: str, max_tokens: int) -> tuple[str, dict]:
    import openai

    cliente = openai.OpenAI(max_retries=0, timeout=30)  # sin reintentos ocultos: la latencia medida es una sola llamada
    try:
        r = cliente.chat.completions.create(
            model=MODELO,
            max_tokens=max_tokens,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": sistema}, {"role": "user", "content": usuario}],
        )
    except openai.RateLimitError as e:
        raise ErrorAPI("limite_de_uso", str(e)) from e
    except (openai.APIConnectionError, openai.APITimeoutError) as e:
        raise ErrorAPI("sin_conexion", str(e)) from e
    except openai.AuthenticationError as e:
        raise ErrorAPI("autenticacion", str(e)) from e
    except openai.APIStatusError as e:
        raise ErrorAPI(f"http_{e.status_code}", str(e)) from e
    uso = {"tokens_entrada": r.usage.prompt_tokens, "tokens_salida": r.usage.completion_tokens}
    return r.choices[0].message.content or "", uso


def _llamar_anthropic(sistema: str, usuario: str, max_tokens: int) -> tuple[str, dict]:
    # ponytail: sin probar en vivo (no hay ANTHROPIC_API_KEY todavía)
    import anthropic

    cliente = anthropic.Anthropic(max_retries=0, timeout=30)
    try:
        r = cliente.messages.create(
            model=MODELO,
            max_tokens=max_tokens,
            output_config={"effort": "low"},
            system=sistema,
            messages=[{"role": "user", "content": usuario}],
        )
    except anthropic.RateLimitError as e:
        raise ErrorAPI("limite_de_uso", str(e)) from e
    except (anthropic.APIConnectionError, anthropic.APITimeoutError) as e:
        raise ErrorAPI("sin_conexion", str(e)) from e
    except anthropic.AuthenticationError as e:
        raise ErrorAPI("autenticacion", str(e)) from e
    except anthropic.APIStatusError as e:
        raise ErrorAPI(f"http_{e.status_code}", str(e)) from e
    texto = "".join(b.text for b in r.content if b.type == "text").strip()
    texto = re.sub(r"^```(?:json)?\s*|\s*```$", "", texto)  # Claude a veces envuelve el JSON en un bloque de código
    uso = {"tokens_entrada": r.usage.input_tokens, "tokens_salida": r.usage.output_tokens}
    return texto, uso


PROVEEDORES = {"openai": _llamar_openai, "anthropic": _llamar_anthropic}


def llamar_modelo(sistema: str, usuario: str, max_tokens: int = 400) -> tuple[str, dict]:
    return PROVEEDORES[PROVEEDOR](sistema, usuario, max_tokens)


# 4. MEDICIÓN: USD por 1M de tokens, precios estándar publicados.
# Fuentes (consultadas 2026-12-14): developers.openai.com/api/docs/pricing , platform.claude.com/docs pricing
PRECIOS = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-5.4-nano": (0.20, 1.25),
    "claude-haiku-5-5": (0.10, 0.50),
}
if MODELO not in PRECIOS:
    sys.exit(f"Modelo {MODELO} sin precio cargado en PRECIOS: agregalo antes de medir.")


def costo_usd(uso: dict) -> float:
    entrada, salida = PRECIOS[MODELO]
    return (uso["tokens_entrada"] * entrada + uso["tokens_salida"] * salida) / 1_000_000


def _errores(e: Exception) -> list[dict]:
    if isinstance(e, ValidationError):
        return [{"campo": ".".join(map(str, err["loc"])) or ("(json)" if err["type"] == "json_invalid" else "(objeto)"),
                 "error": err["msg"]} for err in e.errors()]
    return [{"campo": "(json)", "error": str(e)}]


# 5. MANEJO DE ERRORES: un reintento con el error como feedback, después error estructurado
def motor(entrada: Entrada, max_tokens: int = 400) -> dict:
    usuario = PROMPT_USUARIO.format(
        canal=entrada.canal.value, id_pedido=entrada.id_pedido, consulta=enmascarar_pii(entrada.consulta)
    )
    uso_total = {"tokens_entrada": 0, "tokens_salida": 0}
    inicio = time.perf_counter()
    errores: list[dict] = []
    for intento in (1, 2):
        prompt = usuario if intento == 1 else usuario + "\n\n" + PROMPT_CORRECCION.format(errores=json.dumps(errores, ensure_ascii=False))
        try:
            texto, uso = llamar_modelo(PROMPT_SISTEMA, prompt, max_tokens)
        except ErrorAPI as e:
            log.error("error de API (%s) en intento %d", e.tipo, intento)
            return {"error": {"tipo": "api", "codigo": e.tipo, "detalle": e.detalle[:300], "intentos": intento},
                    "tokens": uso_total, "costo_usd": costo_usd(uso_total),
                    "latencia_ms": round((time.perf_counter() - inicio) * 1000, 1)}
        for k in uso_total:
            uso_total[k] += uso[k]
        try:
            salida = Salida.model_validate_json(texto)
            break
        except (ValidationError, ValueError) as e:
            errores = _errores(e)
            log.warning("intento %d: salida inválida en %s", intento, errores)
    else:
        return {"error": {"tipo": "validacion", "campos": errores, "intentos": 2},
                "tokens": uso_total, "costo_usd": round(costo_usd(uso_total), 6),
                "latencia_ms": round((time.perf_counter() - inicio) * 1000, 1)}
    return {"salida": salida.model_dump(mode="json"), "intentos": intento, "tokens": uso_total,
            "costo_usd": round(costo_usd(uso_total), 6), "latencia_ms": round((time.perf_counter() - inicio) * 1000, 1)}


# 5 consultas de medición, con datos ficticios (incluye una confusa y una fuera de tema)
CONSULTAS = [
    Entrada(consulta="Hola, compré unas zapatillas hace una semana y todavía no llegan. ¿Me dicen dónde está mi pedido?", id_pedido="A-1043", canal="whatsapp"),
    Entrada(consulta="La campera me quedó chica, ¿la puedo cambiar por un talle L?", id_pedido="A-2210"),
    Entrada(consulta="Quiero devolver el televisor, llegó con la pantalla rota. Mi DNI es 30.123.456.", id_pedido="A-3307"),
    Entrada(consulta="eh lo del otro dia no anduvo, igual el que vino no era, o sea si pero no, que hago??", id_pedido="A-4120", canal="whatsapp"),
    Entrada(consulta="¿Me recomendás una receta de empanadas tucumanas para el finde?", id_pedido="A-5001"),
]


def _imprimir_tabla(filas: list[tuple]) -> None:
    print("\n| # | Consulta | ¿Validó? | Tokens (entrada / salida) | Costo USD | Latencia ms |")
    print("|---|---|---|---|---|---|")
    for i, (e, r) in enumerate(filas, 1):
        ok = "Sí" if "salida" in r else "No"
        if r.get("intentos", 1) == 2:
            ok += " (2do intento)"
        t = r["tokens"]
        print(f"| {i} | {e.consulta[:45]}... | {ok} | {t['tokens_entrada']} / {t['tokens_salida']} | {r['costo_usd']:.6f} | {r['latencia_ms']:.0f} |")
    n = len(filas)
    prom = lambda f: sum(f(r) for _, r in filas) / n
    print(f"| | **Promedio** | {sum('salida' in r for _, r in filas)}/{n} | "
          f"{prom(lambda r: r['tokens']['tokens_entrada']):.0f} / {prom(lambda r: r['tokens']['tokens_salida']):.0f} | "
          f"{prom(lambda r: r['costo_usd']):.6f} | {prom(lambda r: r['latencia_ms']):.0f} |")


if __name__ == "__main__":
    print(f"Proveedor: {PROVEEDOR} | Modelo: {MODELO}\n")
    if "--demo-error" in sys.argv:
        # Error real: max_tokens=20 corta el JSON a mitad, falla la validación dos veces.
        print(json.dumps(motor(CONSULTAS[1], max_tokens=20), ensure_ascii=False, indent=2))
        sys.exit(0)
    filas = []
    for e in CONSULTAS:
        r = motor(e)
        print(json.dumps(r, ensure_ascii=False, indent=2))
        filas.append((e, r))
    _imprimir_tabla(filas)
