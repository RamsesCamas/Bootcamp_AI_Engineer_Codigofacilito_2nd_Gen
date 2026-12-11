# Práctica de la Clase 15: guardrails, datos personales, mínimo privilegio y trazas

El clasificador de tickets de la Clase 14, ahora con herramientas que hacen cosas, y los ataques de la Clase 2 en contra. No importa nada de agente-operador: cada paso es un proyecto chico y completo, en su carpeta.

| Paso | Carpeta | Qué agrega |
|---|---|---|
| 1 | `paso-1/` | El agente de triaje y 6 ataques: 3 logran su objetivo |
| 2 | `paso-2/` | Tres capas contra prompt injection: marcas sin escape, detector y contrato |
| 3 | `paso-3/` | Datos personales: se tapan antes del LLM y no salen en la respuesta |
| 4 | `paso-4/` | Mínimo privilegio: perfiles, permisos y aprobación |
| 5 | `paso-5/` | Trazas, alertas y la puerta de seguridad en el CI |

## De dónde viene cada pieza

| En la práctica | En agente-operador | Clase |
|---|---|---|
| Los 6 ataques | `data/tickets_ataque.jsonl` | 2 |
| Las marcas `<<<` y `>>>` | Los delimitadores de la v2 del clasificador (`prompts/`) | 2 |
| `interpretar` y `validar` | `contracts/structured_output.py` | 3 |
| `politica.py` | Permisos por rol en `agents/tools.py` | 5 |
| La aprobación de `reembolsar` | La aprobación humana de `agents/equipo.py` | 12 |
| `traza.py` | La traza de los agentes (`agents/`) y el logging de `core/` | 1 y 4 |
| `puerta.py` y el workflow | La puerta de la práctica de la Clase 14 | 14 |
| El detector y la redacción | Todavía no están en el proyecto | 15 |

## Cómo se usa

Cada paso se corre solo, desde su carpeta:

```bash
cd practicas/clase-15/paso-1
uv run pytest
uv run atacar.py
```

Para ver qué agregó un paso:

```bash
git diff --stat HEAD:./paso-1 HEAD:./paso-2
```

El LLM real usa la `GEMINI_API_KEY` o la `GROQ_API_KEY` del `.env` de la raíz del repo, el mismo de agente-operador. Sin llave, todo funciona con el LLM falso.

El reto para la Clase 16 está en [reto.md](reto.md).
