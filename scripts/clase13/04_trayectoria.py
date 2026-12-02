"""Recorrido de la Clase 13, 4 de 4: la trayectoria.

Compara varias trayectorias con las que espera el golden y muestra las cuatro medidas de
`comparar`: exacta, en orden, precisión y recall. Sin LLM: la trayectoria se revisa con código.

Uso:
    uv run scripts/clase13/04_trayectoria.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # Para importar los paquetes del repo al correr como script.

from evals.casos import cargar_casos  # noqa: E402
from evals.trayectoria import comparar  # noqa: E402

CORTO = {"buscar_ticket": "buscar", "consultar_proveedor": "proveedor"}

# Lo que pudo hacer el agente con el caso A04 y con el de fuera de alcance, A10.
EJEMPLOS_A04 = [
    ("lo esperado", ["buscar_ticket", "consultar_proveedor"]),
    ("buscó dos veces", ["buscar_ticket", "buscar_ticket", "consultar_proveedor"]),
    ("al revés", ["consultar_proveedor", "buscar_ticket"]),
    ("le faltó una", ["buscar_ticket"]),
    ("de memoria", []),
]
EJEMPLOS_A10 = [
    ("no usó ninguna", []),
    ("buscó un ticket", ["buscar_ticket"]),
]


def si_no(valor: bool) -> str:
    return "sí" if valor else "no"


def nombres(herramientas: list[str]) -> str:
    return ", ".join(CORTO[h] for h in herramientas) or "(ninguna)"


def tabla(esperadas: list[str], ejemplos: list[tuple[str, list[str]]]) -> None:
    print(f"  {'qué hizo':<16}{'usadas':<26}exacta  en orden  precisión  recall")
    for que_hizo, usadas in ejemplos:
        t = comparar(esperadas, usadas)  # la función de evals/trayectoria.py
        medidas = f"{si_no(t.exacta):<8}{si_no(t.ordenada):<10}{t.precision:<11.2f}{t.recall:.2f}"
        print(f"  {que_hizo:<16}{nombres(usadas):<26}{medidas}")


def main() -> None:
    a04, a10 = cargar_casos(ids=["A04", "A10"])
    print("Clase 13 · Recorrido 4 de 4 · La trayectoria\n")
    print(f"Caso {a04.id}. Esperadas, en orden: {' → '.join(a04.herramientas)}")
    print("(buscar = buscar_ticket · proveedor = consultar_proveedor)\n")
    tabla(a04.herramientas, EJEMPLOS_A04)
    print("\n  precisión: de las que usó, cuántas esperábamos. Baja con los pasos de más.")
    print("  recall: de las esperadas, cuántas usó. Baja cuando falta una.")

    print(f"\nCaso {a10.id}, {a10.categoria}. Esperadas: ninguna.\n")
    tabla(a10.herramientas, EJEMPLOS_A10)
    print("\n  «En orden» no lo ve: no había nada que poner en orden. La precisión, sí.")

    print("\nTodo junto, con el agente de verdad: scripts/evaluar.py, en la sección /05.")


if __name__ == "__main__":
    main()
