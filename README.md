# fde-tiendasur

Motor LLM base para el área de Atención al Cliente de TiendaSur (curso Forward Deployed Engineer, Pre-Entrega 2).

Recibe una consulta de un cliente (pedido, cambio o devolución), la envía a un modelo de lenguaje y devuelve un borrador de respuesta validado con Pydantic, junto con los tokens usados, el costo en USD y la latencia en ms.

## Cómo correrlo desde un clon limpio

Requiere Python 3.10 o superior.

```bash
git clone https://github.com/luisvid/fde-tiendasur.git
cd fde-tiendasur
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # completar OPENAI_API_KEY
```

```bash
python tests/test_motor.py          # chequeo sin API key (modelo simulado)
python src/motor.py                 # corre las 5 consultas de medición e imprime la tabla
python src/motor.py --demo-error    # error real: max_tokens=20 corta el JSON y falla dos veces
```

## Configuración (`.env`)

| Variable | Valor |
|---|---|
| `LLM_PROVIDER` | `openai` (por defecto) o `anthropic` |
| `LLM_MODEL` | opcional. Por defecto `gpt-4o-mini` o `claude-haiku-5-5` |
| `OPENAI_API_KEY` | clave de OpenAI |
| `ANTHROPIC_API_KEY` | clave de Anthropic (solo si `LLM_PROVIDER=anthropic`) |

El camino de Anthropic está implementado pero todavía no se probó con una clave real.

## Contrato de datos

- `Entrada`: `consulta` (5 a 2000 caracteres), `id_pedido` (patrón `A-0000`), `canal` (Enum `email` o `whatsapp`).
- `Salida`: `categoria` (Enum `estado_pedido`, `cambio`, `devolucion` u `otra`), `respuesta_sugerida` (20 a 1200 caracteres), `cita_politica` (patrón `POL-n.n` o null), `requiere_humano`, `motivo_derivacion`, `confianza` (0 a 1).
- Regla cruzada: un cambio o una devolución sin cita, una confianza menor a 0.6 o la categoría `otra` obligan a `requiere_humano = true` con un motivo.

## Manejo de errores

- Salida inválida: se registra qué campo falló y se reintenta una vez, pasándole el error al modelo. Si falla de nuevo, devuelve `{"error": {"tipo": "validacion", "campos": [...]}}`.
- Error de API (límite de uso, sin conexión, autenticación, HTTP): devuelve `{"error": {"tipo": "api", "codigo": ...}}` sin reintentar.
- Los tokens, el costo y la latencia suman todos los intentos.
- El DNI y los números de tarjeta se enmascaran antes de enviar el texto al proveedor.

## Medición (gpt-4o-mini, 2026-12-14)

5 consultas ficticias, incluidas una confusa y una fuera de tema: 5/5 validaron al primer intento. En promedio usaron 328 tokens de entrada y 100 de salida, con un costo de USD 0,000110 y una latencia de 2757 ms por consulta. La meta de la PE1 es USD 0,05 o menos y 3 s o menos.

## Estructura

```
.env.example
.gitignore
README.md
requirements.txt
src/motor.py
tests/test_motor.py
```
