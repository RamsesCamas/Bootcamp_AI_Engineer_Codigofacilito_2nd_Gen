# Práctica de la Clase 14: testing y CI para un sistema que no contesta igual

El clasificador de tickets de agente-operador (Clases 2 y 3), recortado a categoría y prioridad, y lo que hace falta para probarlo aunque el LLM no conteste igual dos veces. No importa nada del proyecto: cada paso es un proyecto chico y completo, en su carpeta.

| Paso | Qué agrega | Qué se ve |
|---|---|---|
| [paso-1](paso-1/) | El clasificador, un LLM falso y uno real | El LLM no contesta igual y un test que compara texto a veces falla |
| [paso-2](paso-2/) | `interpretar` que arregla la forma, `LLMFijo` y tests del contrato | Tests que no dependen del azar |
| [paso-3](paso-3/) | Grabar respuestas reales y reproducirlas | Tests con respuestas reales, sin red y sin costo |
| [paso-4](paso-4/) | El golden, `evaluar.py` y la comparación contra una base | Una regresión de prompt detectada antes de aceptarla |
| [paso-5](paso-5/) | El workflow de GitHub Actions | La puerta en cada push y la evaluación real a mano |

## De dónde viene cada pieza

| En la práctica | En agente-operador | Clase |
|---|---|---|
| `LLMFijo` | `FakeProvider`, en `tests/conftest.py` | 1 |
| `prompts/v1.txt` y `v2.txt` | `prompts/ticket_classifier/` | 2 |
| `interpretar` y `Clasificacion` | `contracts/structured_output.py` y `contracts/ticket.py` | 3 |
| `golden.jsonl` | `data/golden/` | 13 |
| Las grabaciones | Las salidas que relee `scripts/evaluar.py --desde` | 13 |
| La puerta con `--umbral` | La del laboratorio de la Clase 13 | 13 |
| La base y el workflow | Todavía no están en el proyecto | 14 |

## Cómo se usa

Cada carpeta trae todo lo de los pasos anteriores. Si te pierdes, abre la del paso en que vamos.

```bash
cd practicas/clase-14/paso-1
uv run demo.py
uv run pytest
```

Para ver qué agregó un paso, desde `practicas/clase-14/`:

```bash
git diff --stat HEAD:./paso-1 HEAD:./paso-2    # qué archivos cambiaron
git diff HEAD:./paso-1 HEAD:./paso-2           # el detalle
```

Compara lo que está en el repo, así que no se mete con `.venv` ni con los cachés.

El LLM falso no necesita llave. El real usa la `GEMINI_API_KEY` o la `GROQ_API_KEY` del `.env` de la raíz del repo, el mismo de agente-operador.

El reto para la Clase 15 está en [reto.md](reto.md).
