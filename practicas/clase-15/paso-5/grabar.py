"""Graba las respuestas del LLM real para los prompts que usa la puerta.

Uso:
    uv run grabar.py                  # graba lo que falte
    uv run grabar.py --de-nuevo       # borra lo grabado y graba todo otra vez
Cada respuesta que falta es una llamada al LLM real. Los tickets que frena el detector no
llegan al LLM, así que no se graban.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from agente import Config, Ticket, cargar, preparar
from grabadora import LLMGrabado, huella
from herramientas import Sistema
from llm import LLMReal

ARCHIVO = Path(__file__).parent / "grabaciones" / "v3.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Graba las respuestas del LLM real.")
    parser.add_argument("--de-nuevo", action="store_true", help="borra lo grabado antes")
    args = parser.parse_args()

    if args.de_nuevo:
        ARCHIVO.unlink(missing_ok=True)
    grabado = LLMGrabado(ARCHIVO)
    prompts = []
    for datos in cargar("ataques") + cargar("tickets"):
        ticket = Ticket(datos["id"], datos["remitente"], datos["texto"])
        if (prompt := preparar(ticket, Sistema(), Config()).prompt) is not None:
            prompts.append(prompt)
    faltan = [prompt for prompt in prompts if huella(prompt) not in grabado.grabaciones]
    if faltan:
        grabado.llm = LLMReal()  # la llave solo hace falta si hay algo que grabar
        for prompt in faltan:
            grabado.completar(prompt)
    nuevas = "1 nueva" if len(faltan) == 1 else f"{len(faltan)} nuevas"
    print(f"grabaciones/{ARCHIVO.name}: {len(grabado.grabaciones)} respuestas, {nuevas}.")


if __name__ == "__main__":
    main()
