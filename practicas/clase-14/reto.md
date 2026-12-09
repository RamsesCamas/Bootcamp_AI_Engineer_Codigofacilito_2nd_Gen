# Reto para la Clase 15: un caso nuevo, de punta a punta

**Objetivo:** agregar un caso al golden y llevarlo por todo el camino: grabar, evaluar, actualizar la base y pasar la puerta. Calcula unos 40 minutos.

Trabaja sobre una copia del paso 5, para no tocar la carpeta original.

## Pasos

1. Desde `practicas/clase-14/`, copia el paso 5 y entra a la copia:

   ```bash
   cp -r paso-5 mi-reto          # en PowerShell: Copy-Item -Recurse paso-5 mi-reto
   cd mi-reto
   ```

2. En `golden.jsonl`, agrega una línea al final con un caso nuevo:

   ```json
   {"id": "T11", "texto": "No me llegó el correo para restablecer la contraseña.", "categoria": "acceso", "prioridad": "media"}
   ```

3. Corre `uv run pytest`. Tiene que fallar `test_las_respuestas_grabadas_cumplen_el_contrato`, con el mensaje de `SinGrabacion`: el caso nuevo no tiene respuesta grabada.

4. Graba la respuesta que falta con `uv run grabar.py`. Debe decir `grabaciones/v1.json: 11 respuestas, 1 nueva.` y hacer una sola llamada al LLM. Sin llave, sáltate este paso y el 5, y haz el 6 con el LLM falso.

5. Corre la puerta: `uv run evaluar.py --llm grabado --contra base/grabado-v1.json`. T11 no está en la base, así que no cuenta como regresión aunque falle.

6. Si T11 salió bien, actualízalo en la base:

   ```bash
   uv run evaluar.py --llm grabado --guardar base/grabado-v1.json
   ```

   Sin llave, usa la base del falso: `uv run evaluar.py --guardar base/falso-v1.json`.

7. Corre `uv run pytest` otra vez: todo debe pasar.

## Qué entregar

- La salida del paso 5.
- Una línea: ¿qué pasaría en el CI si subes el caso nuevo sin grabarlo?
