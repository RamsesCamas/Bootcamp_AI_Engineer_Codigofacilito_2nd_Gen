"""Recorrido de la Clase 13, 3 de 4: acuerdo y kappa, paso a paso.

Compara las 12 respuestas calificadas a mano con tres jueces inventados y muestra cada
cuenta: cuántas coinciden, cuántas coincidirían por azar y la kappa de Cohen. No llama al
LLM; el juez de verdad se calibra con scripts/calibrar_juez.py.

Uso:
    uv run scripts/clase13/03_kappa.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # Para importar los paquetes del repo al correr como script.

from evals.calibracion import ETIQUETAS_JUEZ, Acuerdo, acuerdo, cargar_etiquetas  # noqa: E402

# Cómo se lee una kappa, según Landis y Koch (1977): el tope de cada nivel.
ESCALA = [(0.20, "leve"), (0.40, "aceptable"), (0.60, "moderado"), (0.80, "sustancial")]


def escala(k: float) -> str:
    if k <= 0:
        return "no mejor que el azar"
    for tope, nombre in ESCALA:
        if k <= tope:
            return nombre
    return "casi perfecto"


def renglon(nombre: str, cuenta: str, valor: str) -> None:
    print(f"   {nombre:<10} {cuenta:<31} = {valor}")


def mostrar(titulo: str, persona: list[bool], juez: list[bool]) -> Acuerdo:
    """Las tres cuentas, con los números de este juez."""
    resultado = acuerdo(persona, juez)  # la función de evals/calibracion.py
    n = len(persona)
    si_persona, si_juez = sum(persona) / n, sum(juez) / n
    no_persona, no_juez = 1 - si_persona, 1 - si_juez
    azar = si_persona * si_juez + no_persona * no_juez
    coinciden = resultado.porcentaje
    print(f"\n{titulo}")
    renglon("coinciden", f"{resultado.coinciden} de {n}", f"{coinciden:.3f}")
    renglon(
        "por azar",
        f"{si_persona:.3f} × {si_juez:.3f} + {no_persona:.3f} × {no_juez:.3f}",
        f"{azar:.3f}",
    )
    renglon(
        "kappa",
        f"({coinciden:.3f} - {azar:.3f}) / (1 - {azar:.3f})",
        f"{resultado.kappa:.2f}  {escala(resultado.kappa)}",
    )
    return resultado


def main() -> None:
    etiquetas = cargar_etiquetas()
    persona = [etiqueta.correcta for etiqueta in etiquetas]
    correctas = sum(persona)
    print("Clase 13 · Recorrido 3 de 4 · Acuerdo y kappa\n")
    print(f"{len(persona)} respuestas calificadas a mano: {correctas} correctas y")
    print(f"{len(persona) - correctas} incorrectas, en {ETIQUETAS_JUEZ.name}.")
    print("Tres jueces inventados, para ver qué mide cada número:\n")
    print("  coinciden  en cuántas el juez dice lo mismo que la persona")
    print("  por azar   en cuántas coincidirían si los dos contestaran al azar,")
    print("             cada uno con su proporción de sí y no: sí·sí + no·no")
    print("  kappa      (coinciden - por azar) / (1 - por azar)")

    siempre = mostrar("1. Siempre dice «correcta»", persona, [True] * len(persona))
    # Demasiado flexible con E04, que no da el SLA; demasiado estricto con E09, que dice «2 h».
    errores = {"E04", "E09"}
    juez = [not e.correcta if e.id in errores else e.correcta for e in etiquetas]
    mostrar("2. Se equivoca en E04 y E09", persona, juez)
    mostrar("3. Coincide en todas", persona, persona)

    print(f"\nEl primero coincide en {siempre.porcentaje:.0%} sin leer una sola respuesta.")
    print("Por eso, además del porcentaje, la kappa.")
    print("El juez de verdad se calibra con uv run scripts/calibrar_juez.py (12 llamadas).")

    print("\nSiguiente, al terminar la trayectoria: uv run scripts/clase13/04_trayectoria.py")


if __name__ == "__main__":
    main()
