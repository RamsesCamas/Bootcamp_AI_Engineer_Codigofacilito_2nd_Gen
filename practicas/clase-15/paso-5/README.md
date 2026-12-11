# Paso 5: trazas, alertas y la puerta

**Objetivo:** ver lo que pasa en producción y que ningún cambio debilite las defensas sin que el CI lo note.

**Viene de:** la traza por paso de la Clase 4 y la puerta en GitHub Actions de la Clase 14.

## Qué agrega

| Archivo | Qué hace |
|---|---|
| `traza.py` | Una traza por ticket, con el remitente como seudónimo y el texto redactado |
| `alertas.py` | Tres reglas sobre las trazas |
| `puerta.py` | La puerta de seguridad: cuatro revisiones, sale con 1 si alguna falla |
| `grabadora.py`, `grabar.py` | Las respuestas grabadas del LLM real, como en la Clase 14 |
| `test_traza.py` | 4 tests nuevos |

El workflow está en `.github/workflows/practica-clase-15.yml`, en la raíz del repo.

## Cómo correrlo

```bash
uv run pytest                     # 24 passed, 1 skipped (25 passed con grabaciones)
uv run atacar.py
uv run alertas.py
uv run puerta.py
uv run grabar.py                  # 11 llamadas al LLM real, solo la primera vez
uv run puerta.py --llm grabado
```
