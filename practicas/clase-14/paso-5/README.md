# Paso 5: la puerta en CI

**Objetivo:** que la puerta corra sola en cada push, sin gastar ni pedir llaves, y dejar la evaluación que sí gasta para cuando cambia el prompt o el modelo.

**Viene de:** el laboratorio de la Clase 13, donde `--umbral` hace que `evaluar.py` salga con código 1. Aquí esa salida la revisa GitHub Actions en cada push.

| Archivo | Qué hace |
|---|---|
| `.github/workflows/practica-clase-14.yml` | En la raíz del repo, porque GitHub solo lee workflows de ahí. Dos jobs: `puerta` y `evaluacion-real` |
| `base/grabado-v1.json` | La base con las respuestas reales grabadas. Contra ella compara el CI |

El job `puerta` corre en cada push y en cada pull request que toque `practicas/clase-14/`: estilo, tests y la evaluación con las respuestas grabadas contra la base. No llama al LLM.

El job `evaluacion-real` corre solo a mano: llama al LLM real con tres repeticiones por caso y pide al menos 80% de correctas. Usa el secreto `GEMINI_API_KEY` del repo (Settings → Secrets and variables → Actions). Se lanza en Actions → Práctica Clase 14 → Run workflow.

## Córrelo como lo corre el CI

```bash
uv sync --locked
uv run ruff check . && uv run ruff format --check .
uv run pytest
uv run evaluar.py --llm grabado --contra base/grabado-v1.json
```

## Qué observar

- Lo que corre en cada push no gasta ni necesita llaves. Lo que gasta, corre a mano cuando cambia el prompt o el modelo.
- Si alguien cambia el prompt y no graba, el CI falla con el mensaje de `SinGrabacion`. Si graba y el cambio empeora casos, falla por regresiones.
