"""Recorrido de la Clase 13, 1 de 4: el golden.

Muestra los casos del golden por categoría, un caso campo por campo y qué pasa cuando un
caso está mal escrito. No llama al LLM.

Uso:
    uv run scripts/clase13/01_golden.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # Para importar los paquetes del repo al correr como script.

from evals.casos import GOLDEN_AGENTE, Caso, cargar_casos  # noqa: E402


def main() -> None:
    casos = cargar_casos()
    print("Clase 13 · Recorrido 1 de 4 · El golden\n")
    print(f"Un golden es una lista de casos escritos a mano. Este tiene {len(casos)},")
    print(f"uno por línea, en {GOLDEN_AGENTE.relative_to(ROOT).as_posix()}.\n")

    print("Por categoría:")
    por_categoria: dict[str, list[str]] = {}
    for caso in casos:
        por_categoria.setdefault(caso.categoria, []).append(caso.id)
    for categoria, ids in por_categoria.items():
        print(f"  {categoria:<20} {' '.join(ids)}")

    caso = cargar_casos(ids=["A04"])[0]
    print(f"\nUn caso, campo por campo: {caso.id}")
    print(f"  pregunta      {caso.pregunta}")
    for i, hecho in enumerate(caso.hechos, 1):
        print(f"  {'hechos' if i == 1 else '':<13} {i}. {hecho}")
    print(f"  herramientas  {' → '.join(caso.herramientas)}")
    print(f"  fuente        {caso.fuente}")
    print("\n  Los hechos los revisa el juez; las herramientas, el código.")
    print("  La fuente dice de dónde sale cada hecho, por si cambian los datos.")

    fuera = cargar_casos(ids=["A10"])[0]
    print(f"\n{fuera.id} es de {fuera.categoria}: herramientas = {fuera.herramientas}.")
    print("Ahí lo correcto es no usar ninguna.")

    print("\nUn caso mal escrito truena antes de evaluar:")
    try:
        Caso(
            id="X01",
            categoria="un dato",
            pregunta="¿Cómo va el T-1042?",
            hechos=[],
            herramientas=["buscar_ticket"],
            fuente="data/tickets_db.json: T-1042",
        )
    except ValidationError as e:
        error = e.errors()[0]
        print("  Sin hechos:")
        print(f"    {error['loc'][0]}: {error['msg']}")
    try:
        cargar_casos(ids=["A99"])
    except ValueError as e:
        print("  Con un id que no está en el golden:")
        print(f"    {e}")

    print("\nSiguiente, al terminar el juez: uv run scripts/clase13/02_juez.py")


if __name__ == "__main__":
    main()
