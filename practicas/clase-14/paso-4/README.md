# Paso 4: el golden y la regresión de un prompt

**Objetivo:** detectar que un cambio de prompt empeora casos que ya funcionaban, antes de aceptarlo.

**Viene de:** el v1 y el v2 de `prompts/ticket_classifier/` (Clase 2) y el golden de `data/golden/` (Clase 13). Lo nuevo es comparar caso por caso contra una base guardada.

| Archivo | Qué hace |
|---|---|
| `evaluar.py` | Nuevo. Corre el golden, compara contra una base y sale con código 1 si la puerta no pasa |
| `prompts/v2.txt` | Nuevo. Una versión «más corta» del prompt: quitó los criterios de prioridad |
| `base/falso-v1.json` | El resultado del prompt v1 con el LLM falso, guardado como base |
| `test_evaluar.py` | Nuevo. La mayoría con repeticiones, regresiones y mejoras, y la regresión del v2 escrita como test |

## Córrelo

```bash
uv run evaluar.py                                         # 9/10
uv run evaluar.py --prompt v2 --contra base/falso-v1.json # 4/10, 5 regresiones, código 1
uv run evaluar.py --llm grabado                           # con las respuestas reales
uv run pytest                                             # 19 passed
```

## Qué observar

- Con el v2, la categoría sigue en 10/10. Si solo miras ese número, el cambio parece inofensivo.
- La comparación es caso por caso: 9 → 8 puede ser una pérdida, o tres pérdidas y dos mejoras.
- Con el LLM real, `--repeticiones 3` cuenta un caso como correcto si acierta en al menos 2 de 3.
