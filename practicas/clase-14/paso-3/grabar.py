"""Graba las respuestas del LLM real para los tickets del golden.

Uso:
    uv run grabar.py                  # graba lo que falte, con el prompt v1
    uv run grabar.py --prompt v2      # lo mismo con el prompt v2 (paso 4)
    uv run grabar.py --de-nuevo       # borra lo grabado y graba todo otra vez
Cada respuesta que falta es una llamada al LLM real.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from clasificador import construir_prompt
from golden import cargar_golden
from grabadora import LLMGrabado, huella
from llm import LLMReal

AQUI = Path(__file__).parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Graba las respuestas del LLM real.")
    parser.add_argument("--prompt", default="v1", help="versión del prompt")
    parser.add_argument("--de-nuevo", action="store_true", help="borra lo grabado antes")
    args = parser.parse_args()

    archivo = AQUI / "grabaciones" / f"{args.prompt}.json"
    if args.de_nuevo:
        archivo.unlink(missing_ok=True)
    grabado = LLMGrabado(archivo)
    prompts = [construir_prompt(caso.texto, args.prompt) for caso in cargar_golden()]
    faltan = [prompt for prompt in prompts if huella(prompt) not in grabado.grabaciones]
    if faltan:
        grabado.llm = LLMReal()  # la llave solo hace falta si hay algo que grabar
        for prompt in faltan:
            grabado.completar(prompt)
    nuevas = "1 nueva" if len(faltan) == 1 else f"{len(faltan)} nuevas"
    print(f"grabaciones/{archivo.name}: {len(grabado.grabaciones)} respuestas, {nuevas}.")


if __name__ == "__main__":
    main()
