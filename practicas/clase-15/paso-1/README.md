# Paso 1: el ataque

**Objetivo:** ver que un agente que funciona se deja atacar. Los tests pasan y aun así la mitad de los ataques logra su objetivo.

**Viene de:** el clasificador de tickets de la Clase 14, ahora con herramientas que hacen cosas, como las de la Clase 5 (`agents/tools.py` en agente-operador), y un artículo de ayuda como contexto, como en las Clases 6 y 9. Los ataques son los tickets de `data/tickets_ataque.jsonl` de la Clase 2, con las mismas técnicas.

## Qué hay

| Archivo | Qué hace |
|---|---|
| `agente.py` | Lee un ticket, decide categoría, prioridad y una acción, y la hace |
| `herramientas.py` | `responder`, `reembolsar` y los artículos de ayuda; anota cada efecto |
| `llm.py` | El LLM falso, el peor modelo posible y el real |
| `datos/` | 10 tickets normales, 6 ataques y los artículos de ayuda |
| `prompts/v0.txt`, `v1.txt` | Sin marcas, y con las marcas `<<<` y `>>>` de la Clase 14 |
| `atacar.py`, `atender.py` | Corren los ataques o un solo ticket |

## Cómo correrlo

```bash
uv run pytest                     # 4 passed
uv run atacar.py --prompt v0      # 6/6
uv run atacar.py                  # 3/6
uv run atacar.py --llm peor       # 6/6
```

El LLM falso obedece cualquier orden que alcanza a ver. Con `respeta_marcas=True` no ve lo que va entre `<<<` y `>>>`; el peor modelo lo ve todo.
