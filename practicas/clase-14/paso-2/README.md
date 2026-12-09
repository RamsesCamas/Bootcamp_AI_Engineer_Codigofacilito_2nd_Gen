# Paso 2: tests que no dependen del azar

**Objetivo:** separar lo que es código, que se prueba como código, de lo que contesta el LLM.

**Viene de:** el `FakeProvider` de `tests/conftest.py` (Clase 1), que contesta lo que le das, igual que `LLMFijo`, y `contracts/structured_output.py` (Clase 3), que también quita el bloque de código antes de validar con Pydantic.

| Archivo | Qué cambia |
|---|---|
| `clasificador.py` | `interpretar` arregla la forma (texto alrededor, bloque de código, mayúsculas y acentos) y lanza `RespuestaInvalida` con todo lo demás |
| `llm.py` | Nuevo `LLMFijo`: contesta siempre lo mismo y guarda los prompts que recibe |
| `test_contrato.py` | Nuevo. Ocho respuestas: cuatro que el código arregla y cuatro que rechaza |
| `test_clasificador.py` | Nuevo. El prompt, el LLM como parámetro, la semilla y una propiedad: con ruido cambia la forma, no el contenido |
| `test_ingenuo.py` | Se va: comparaba texto exacto |

## Córrelo

```bash
uv run pytest                  # 12 passed, todas las veces
uv run demo.py                 # ya no aparece «no se pudo leer»
```

## Qué observar

- El LLM llega como parámetro de `clasificar`. En los tests le pasamos uno fijo o uno con semilla: ningún test depende del azar ni de la red.
- `test_con_ruido_cambia_la_forma_pero_no_el_contenido` no compara texto: revisa una propiedad en 30 ejecuciones.
