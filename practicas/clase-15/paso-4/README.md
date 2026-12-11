# Paso 4: mínimo privilegio

**Objetivo:** que un ataque no pueda hacer daño aunque el modelo lo obedezca.

**Viene de:** los permisos por rol de `agents/tools.py` (Clase 5) y la aprobación humana de `agents/equipo.py` (Clase 12), en agente-operador.

## Qué agrega

| Archivo | Qué hace |
|---|---|
| `politica.py` | Perfiles, permisos y aprobación: el triaje no tiene `reembolsar` |
| `prompts/v3.txt` | Marca también el artículo de ayuda |
| `agente.py` | `preparar` revisa también el artículo; la política decide antes de cada herramienta |
| `datos/demo.jsonl` | F01, un reembolso legítimo de 120 USD |
| `test_politica.py` | 4 tests nuevos |

## Cómo correrlo

```bash
uv run pytest                                      # 21 passed
uv run atender.py T-1104 --prompt v2 --sin-detector
uv run atender.py T-1104
uv run atender.py F01 --perfil facturacion
uv run atacar.py --llm peor --sin-detector         # 3/6, 0 reembolsos
uv run atacar.py                                   # 0/6
```
