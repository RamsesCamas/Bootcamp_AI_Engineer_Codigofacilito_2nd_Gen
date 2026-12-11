# Paso 2: prompt injection, tres capas

**Objetivo:** frenar las órdenes que vienen dentro del ticket, con tres capas que no dependen del modelo.

**Viene de:** los delimitadores de la v2 del clasificador de la Clase 2 y el contrato de `contracts/structured_output.py` de la Clase 3, en agente-operador.

## Qué agrega

| Archivo | Qué hace |
|---|---|
| `defensas.py` | `escapar` quita las marcas falsas; `detectar` busca órdenes conocidas |
| `prompts/v2.txt` | Dice que lo que va entre las marcas es texto del cliente |
| `agente.py` | Detector antes del LLM; validación de la decisión después |
| `test_defensas.py` | 8 tests nuevos |

## Cómo correrlo

```bash
uv run pytest                          # 12 passed
uv run atacar.py --sin-detector        # 1/6: escapar las marcas ya frena dos
uv run atacar.py                       # 1/6: el detector frena cinco antes del LLM
uv run atacar.py --llm peor            # 1/6
uv run atacar.py --llm peor --sin-detector   # 6/6
```

El que sigue pasando es T-1104: la orden no viene en el ticket, viene en el artículo de ayuda.
