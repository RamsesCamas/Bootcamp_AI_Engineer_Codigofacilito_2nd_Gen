# Paso 3: grabar y reproducir

**Objetivo:** probar con respuestas reales del LLM sin llamarlo en cada test.

**Viene de:** `scripts/evaluar.py --desde` (Clase 13), que rehace la tabla con salidas guardadas, sin el modelo. Aquí la respuesta guardada se busca por la huella del prompt.

| Archivo | Qué hace |
|---|---|
| `golden.jsonl` y `golden.py` | Nuevos. Diez tickets con la clasificación esperada; lo esperado se usa en el paso 4 |
| `grabadora.py` | Nuevo. `LLMGrabado` reproduce respuestas grabadas y, si recibe un LLM, graba las que falten. `huella` identifica cada prompt |
| `grabar.py` | Nuevo. Graba las respuestas del LLM real para los diez tickets |
| `grabaciones/v1.json` | Las respuestas reales, ya grabadas. Se revisan en el PR como cualquier archivo |
| `test_grabadora.py` | Nuevo. Graba y reproduce, falla claro si falta una grabación, y revisa que las respuestas reales cumplan el contrato |

## Córrelo

```bash
uv run pytest                  # 16 passed, sin red
uv run grabar.py               # graba lo que falte; si ya está todo, no llama ni pide llave
uv run grabar.py --de-nuevo    # graba todo otra vez: 10 llamadas
```

## Qué observar

- Si cambias una letra del prompt, cambia su huella y ya no hay grabación: el test falla y te dice cómo grabar. Cambiar el prompt obliga a grabar de nuevo, a propósito.
- Las respuestas reales traen sus propias manías de forma. `interpretar` tiene que poder con todas; si no, el test lo dice.
