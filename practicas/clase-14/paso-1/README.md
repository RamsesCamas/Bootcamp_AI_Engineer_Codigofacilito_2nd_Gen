# Paso 1: un LLM que no contesta igual

**Objetivo:** ver el problema. El mismo ticket y el mismo prompt dan respuestas distintas.

**Viene de:** el clasificador de tickets de agente-operador: el prompt versionado de la Clase 2 (`prompts/ticket_classifier/`) y el contrato de la Clase 3 (`contracts/ticket.py`), con dos de sus cinco campos.

| Archivo | Qué hace |
|---|---|
| `llm.py` | Dos LLM con el mismo método, `completar(prompt)`: `LLMFalso`, sin costo ni llave, y `LLMReal`, con Gemini o Groq |
| `clasificador.py` | `Clasificacion` (el contrato), `construir_prompt`, `interpretar` y `clasificar` |
| `prompts/v1.txt` | El prompt; el ticket va entre `<<<` y `>>>` |
| `demo.py` | Clasifica el mismo ticket varias veces |
| `test_ingenuo.py` | Compara el texto exacto de la respuesta |

## Córrelo

```bash
uv run demo.py                 # con el LLM falso
uv run demo.py --llm real      # con Gemini o Groq: 5 llamadas
uv run pytest                  # córrelo varias veces
```

## Qué observar

- Con el falso, algunas respuestas traen texto alrededor, un bloque de código o mayúsculas. El contenido es el mismo, pero `interpretar` no las puede leer.
- `test_ingenuo.py` pasa unas veces y falla otras, sin que cambie el código. Un test así no sirve: nadie le cree.
