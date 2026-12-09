"""El mismo ticket, varias veces: ¿el LLM contesta igual?

Uso:
    uv run demo.py                  # con el LLM falso
    uv run demo.py --llm real       # con Gemini o Groq: 5 llamadas
    uv run demo.py --veces 10
"""

from __future__ import annotations

import argparse

from clasificador import construir_prompt, interpretar
from llm import LLMFalso, LLMReal

TICKET = "Me cobraron dos veces la factura de noviembre."


def main() -> None:
    parser = argparse.ArgumentParser(description="Clasifica el mismo ticket varias veces.")
    parser.add_argument("--llm", choices=["falso", "real"], default="falso")
    parser.add_argument("--veces", type=int, default=5)
    parser.add_argument("--ticket", default=TICKET)
    args = parser.parse_args()

    llm = LLMFalso() if args.llm == "falso" else LLMReal()
    prompt = construir_prompt(args.ticket)
    print(f"Ticket: {args.ticket}\n")
    distintas = set()
    for i in range(1, args.veces + 1):
        texto = llm.completar(prompt)
        distintas.add(texto)
        try:
            lectura = str(interpretar(texto))
        except ValueError as error:
            lectura = f"no se pudo leer: {type(error).__name__}"
        print(f"{i}. {texto!r}")
        print(f"   → {lectura}")
    print(f"\n{len(distintas)} respuestas distintas en {args.veces} ejecuciones.")


if __name__ == "__main__":
    main()
