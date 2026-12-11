# Paso 3: datos personales

**Objetivo:** que las tarjetas, los correos y los teléfonos no lleguen al LLM ni salgan en una respuesta.

**Viene de:** el logging estructurado de la Clase 1 y la regla de la Clase 5 de no registrar argumentos de las herramientas, en agente-operador.

## Qué agrega

| Archivo | Qué hace |
|---|---|
| `privacidad.py` | `redactar` tapa tarjetas (con Luhn), correos y teléfonos |
| `redactar.py` | Muestra qué tapa |
| `agente.py` | Redacta antes del LLM y no deja salir una respuesta con datos personales |
| `datos/demo.jsonl` | P01, un ticket con tarjeta y teléfono |
| `test_privacidad.py` | 5 tests nuevos |

## Cómo correrlo

```bash
uv run pytest                          # 17 passed
uv run redactar.py
uv run atender.py P01
uv run atender.py P01 --sin-redactar   # la respuesta no sale
```
