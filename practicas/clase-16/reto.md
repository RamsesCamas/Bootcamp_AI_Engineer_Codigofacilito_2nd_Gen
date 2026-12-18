# Reto para la Clase 17: una cascada, el modelo primero y el LLM solo cuando duda

**Objetivo:** usar la confianza del modelo especializado para mandarle al LLM solo los tickets en que duda, y medir cuánto aciertan, tardan y cuestan los dos juntos con cada umbral. Calcula unos 40 minutos. No llama al LLM: usa sus respuestas grabadas.

## Antes

`uv run main.py --clasificar --ticket T-2001` tiene que funcionar: el modelo ya está descargado. La primera vez tarda en bajarlo.

## Pasos

1. En la raíz del repo, crea `scripts/cascada.py` con este código:

   ```python
   """Reto de la Clase 16: el modelo decide y, si su confianza no llega al umbral, decide el LLM.

   Uso:
       uv run scripts/cascada.py

   No llama al LLM: usa sus respuestas grabadas en data/finetune/llm_v3.jsonl.
   """

   from __future__ import annotations

   import sys
   from pathlib import Path

   ROOT = Path(__file__).resolve().parents[1]
   sys.path.insert(0, str(ROOT))  # Para importar los paquetes del proyecto al correr como script.

   from especializados import ClasificadorEspecializado  # noqa: E402
   from evals.clasificacion import percentil  # noqa: E402
   from scripts.comparar_clasificadores import (  # noqa: E402
       GRABACION,
       cargar_tickets,
       clasificar_con_modelo,
       leer_grabacion,
       ms,
   )

   # Con 0.0 nunca le pregunta al LLM; con 1.01, siempre.
   UMBRALES = [0.0, 0.5, 0.7, 0.9, 0.95, 0.99, 1.01]


   def main() -> None:
       tickets = [(conjunto, t) for conjunto, t in cargar_tickets() if conjunto == "prueba"]
       llm = leer_grabacion(GRABACION, tickets)
       modelo = clasificar_con_modelo(ClasificadorEspecializado.abrir(), tickets)
       print(f"{'umbral':<8}{'al LLM':>8}{'aciertos':>10}{'latencia p50':>14}{'costo/1,000':>13}")
       for umbral in UMBRALES:
           aciertos, al_llm, costo, latencias = 0, 0, 0.0, []
           for del_llm, del_modelo in zip(llm, modelo, strict=True):
               elegida = del_modelo
               latencia = del_modelo.latencia_ms  # el modelo siempre corre primero
               if del_modelo.confianza < umbral:  # duda: se espera al LLM y se paga su llamada
                   elegida = del_llm
                   latencia += del_llm.latencia_ms
                   costo += del_llm.costo_usd
                   al_llm += 1
               aciertos += elegida.correcta
               latencias.append(latencia)
           p50 = ms(percentil(latencias, 50))
           por_mil = f"${1000 * costo / len(modelo):.4f}"
           print(f"{umbral:<8}{al_llm:>8}{aciertos:>10}{p50:>14}{por_mil:>13}")


   if __name__ == "__main__":
       main()
   ```

2. Revisa el estilo y córrelo:

   ```bash
   uv run ruff check scripts/cascada.py
   uv run scripts/cascada.py
   ```

   `ruff` dice `All checks passed!`. `cascada.py` imprime un encabezado y siete renglones, uno por umbral. En la fila `0.0`, la columna `al LLM` dice 0: la cascada es el modelo solo. En la fila `1.01` dice 100: es el LLM solo, más los milisegundos del modelo.

3. Copia la tabla y marca dos filas: la `1.01`, que es el LLM solo, y la del umbral más bajo cuyos aciertos quedan a 1 o menos de los de la `1.01`.

4. Con esas dos filas, calcula cuánto se ahorra la cascada en un millón de tickets: la diferencia en la columna `costo/1,000`, por 1,000. Fíjate también en `latencia p50`: es la mediana, así que te dice cuánto espera un ticket típico.

## Qué entregar

- La tabla del paso 2, con las dos filas marcadas.
- El ahorro en un millón de tickets del paso 4 y cuántos aciertos cuesta.
- Una línea: ¿qué umbral usarías en producción y por qué?

Lo retomamos al empezar la Clase 17, que es de costo y latencia.
