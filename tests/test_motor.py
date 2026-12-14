"""Chequeo sin API key: python tests/test_motor.py"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import motor  # noqa: E402

USO = {"tokens_entrada": 100, "tokens_salida": 50}
OK = json.dumps({"categoria": "estado_pedido", "respuesta_sugerida": "Tu pedido está en camino y llega mañana.",
                 "cita_politica": None, "requiere_humano": False, "motivo_derivacion": None, "confianza": 0.9})


def stub(respuestas):
    llamadas = []

    def f(sistema, usuario, max_tokens=400):
        llamadas.append(usuario)
        return respuestas[len(llamadas) - 1], USO
    motor.llamar_modelo = f
    return llamadas


e = motor.Entrada(consulta="¿Dónde está mi pedido?", id_pedido="A-1043")

# éxito al primer intento
llamadas = stub([OK])
r = motor.motor(e)
assert r["salida"]["categoria"] == "estado_pedido" and len(llamadas) == 1

# devolución sin derivar falla, el reintento lleva el error y corrige
malo = json.loads(OK) | {"categoria": "devolucion"}
llamadas = stub([json.dumps(malo), OK])
r = motor.motor(e)
assert r["intentos"] == 2 and "no pasó la validación" in llamadas[1]
assert r["tokens"] == {"tokens_entrada": 200, "tokens_salida": 100}  # suma ambos intentos

# dos salidas inválidas: error estructurado con el campo que falló
llamadas = stub(['{"categoria": "queja"', json.dumps(json.loads(OK) | {"confianza": 1.7})])
r = motor.motor(e)
assert r["error"]["tipo"] == "validacion" and r["error"]["campos"][0]["campo"] == "confianza", r
assert len(llamadas) == 2

# error de API: estructurado, sin reintento
def caida(*a, **k):
    raise motor.ErrorAPI("limite_de_uso", "429")
motor.llamar_modelo = caida
assert motor.motor(e)["error"]["codigo"] == "limite_de_uso"

# PII enmascarada
assert motor.enmascarar_pii("DNI 30.123.456 tarjeta 4111 1111 1111 1111") == "DNI [DNI] tarjeta [TARJETA]"

# contrato de entrada
try:
    motor.Entrada(consulta="hola", id_pedido="B-12")
    raise AssertionError("debía fallar")
except motor.ValidationError as err:
    assert {x["loc"][0] for x in err.errors()} == {"consulta", "id_pedido"}

print("OK: todos los chequeos pasaron")
