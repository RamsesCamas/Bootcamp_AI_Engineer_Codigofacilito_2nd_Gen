# Clase 16: modelos especializados y fine-tuning

Esta clase no trae una práctica aparte: el modelo entra a agente-operador, en el lugar del LLM que clasifica tickets. Este README es el recorrido de la clase, en el orden en que lo vemos. Todos los comandos se corren desde la raíz del repo.

| # | Qué | Dónde | Comando |
|---|---|---|---|
| 1 | El clasificador de hoy: el LLM con el prompt v3 | `prompts/ticket_classifier/v3.yaml` | `uv run main.py --prompt ticket_classifier --ticket T-2001` |
| 2 | Los datos: el LLM escribe tickets y la etiqueta sale de la instrucción | `scripts/generar_sinteticos.py`, `prompts/generador_tickets/v1.yaml` | `uv run scripts/generar_sinteticos.py --por-categoria 5 --salida var/muestra.jsonl` |
| 3 | La prueba: 100 tickets escritos a mano | `data/finetune/prueba.jsonl` | `wc -l data/finetune/*.jsonl` |
| 4 | El fine-tuning, en Colab con GPU | `notebooks/clase16_finetuning_v2.ipynb` | [Abrir en Colab](https://colab.research.google.com/github/RamsesCamas/Bootcamp_AI_Engineer_Codigofacilito_2nd_Gen/blob/main/notebooks/clase16_finetuning_v2.ipynb) |
| 5 | El modelo en el proyecto, sin LLM | `especializados/clasificador.py`, `main.py` | `uv run main.py --clasificar --ticket T-2001` |
| 6 | La comparación: los mismos 125 tickets con los dos | `scripts/comparar_clasificadores.py`, `evals/clasificacion.py` | `uv run scripts/comparar_clasificadores.py --matrices` |

Los comandos 1 y 2 llaman al LLM real: 1 y 5 llamadas. El 5 y el 6 no: el 6 compara contra las respuestas del LLM grabadas en `data/finetune/llm_v3.jsonl`. Para ver la latencia del LLM en vivo, `uv run scripts/comparar_clasificadores.py --en-vivo 3` hace 3 llamadas.

## De dónde viene cada pieza

| En esta clase | En agente-operador | Clase |
|---|---|---|
| El prompt v3, con sus 10 ejemplos | `prompts/ticket_classifier/` | 2 |
| Los 20 tickets etiquetados y los 5 ataques | `data/tickets_etiquetados.jsonl`, `data/tickets_ataque.jsonl` | 2 |
| Las cinco categorías, en un solo lugar | `CATEGORIES` en `prompting/promptkit.py` | 2 |
| El LLM regresa los tickets en JSON válido | `generate_structured` en `contracts/structured_output.py` | 3 |
| Latencia, tokens y costo de cada llamada | `core/llm_client.py` y `core/pricing.py` | 1 |
| Grabar las respuestas del LLM y comparar sin llamarlo | Las grabaciones de la práctica de la Clase 14 | 14 |
| onnxruntime y tokenizers | Ya estaban: los instaló ChromaDB | 6 |

## Qué necesitas

- Para el notebook: una cuenta de Google para Colab. Para publicar tu propio modelo, una de Hugging Face, un token de escritura en el secreto `HF_TOKEN` de Colab, y en la celda de configuración `REPO_HUB = "tu-usuario/un-nombre"`. Sin cuenta, pon `SUBIR_AL_HUB = False`: todo lo demás corre igual.
- Para el proyecto, nada nuevo: `uv sync`. La primera vez que clasificas, el modelo se descarga (unos 270 MB) al caché de Hugging Face, en tu carpeta de usuario; después ya no usa la red.
- Para usar tu modelo en vez del de la clase: `--modelo tu-usuario/un-nombre` en `main.py` o en `comparar_clasificadores.py`, o la variable de entorno `CLASIFICADOR_MODELO`. También acepta una carpeta con los archivos que deja el notebook.

El reto para la Clase 17 está en [reto.md](reto.md).
