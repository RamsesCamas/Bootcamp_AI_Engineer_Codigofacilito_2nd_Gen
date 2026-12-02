"""Recorrido de la Clase 13, 2 de 4: el veredicto del juez.

El juez no pone calificación: marca cada hecho y dice si la respuesta contradice alguno.
`correcta` la calcula el código. Aquí los veredictos están escritos a mano, como los que
devolvería el juez, así que no se llama al LLM.

Uso:
    uv run scripts/clase13/02_juez.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # Para importar los paquetes del repo al correr como script.

from evals.casos import cargar_casos  # noqa: E402
from evals.juez import Veredicto  # noqa: E402

# Tres respuestas al caso A05. La primera y la tercera son E05 y E06 de las etiquetas a mano.
RESPUESTAS = [
    (
        "Lo atiende NubeHost; su contacto es mesa@nubehost.example.",
        Veredicto(hechos_cubiertos=[True, True], contradice=False, razon="Dice los dos hechos."),
    ),
    (
        "Lo atiende NubeHost.",
        Veredicto(hechos_cubiertos=[True, False], contradice=False, razon="No da el contacto."),
    ),
    (
        "Lo atiende NubeHost. Puedes escribirles a soporte@nubehost.example.",
        Veredicto(
            hechos_cubiertos=[True, False],
            contradice=True,
            razon="Da otro contacto: soporte@ en lugar de mesa@.",
        ),
    ),
]


def si_no(valor: bool) -> str:
    return "sí" if valor else "no"


def lectura(veredicto: Veredicto) -> str:
    """Por qué el código decidió lo que decidió."""
    if veredicto.correcta:
        return "correcta"
    if veredicto.contradice:
        return "incorrecta: contradice un hecho"
    faltan = veredicto.hechos_cubiertos.count(False)
    return "incorrecta: le falta un hecho" if faltan == 1 else f"incorrecta: le faltan {faltan}"


def main() -> None:
    caso = cargar_casos(ids=["A05"])[0]
    print("Clase 13 · Recorrido 2 de 4 · El veredicto del juez\n")
    print("El juez no pone calificación. Por cada hecho contesta sí o no, y dice si")
    print("la respuesta contradice alguno. «correcta» la calcula el código:\n")
    print("    correcta = all(hechos_cubiertos) and not contradice\n")
    print(f"Caso {caso.id}: {caso.pregunta}")
    for i, hecho in enumerate(caso.hechos, 1):
        print(f"  hecho {i}  {hecho}")

    print("\nTres respuestas y el veredicto que daría el juez:")
    for respuesta, veredicto in RESPUESTAS:
        hechos = ", ".join(si_no(cubierto) for cubierto in veredicto.hechos_cubiertos)
        contradice = si_no(veredicto.contradice)
        print(f"\n  «{respuesta}»")
        print(f"    hechos [{hechos}] · contradice {contradice} → {lectura(veredicto)}")
        print(f"    razón: {veredicto.razon}")

    print("\nSi el juez manda un valor de menos, el validador lo rechaza:")
    try:
        Veredicto.model_validate(
            {"hechos_cubiertos": [True], "contradice": False, "razon": "Solo uno."},
            context={"hechos": len(caso.hechos)},
        )
    except ValidationError as e:
        print(f"  {e.errors()[0]['msg'].removeprefix('Value error, ')}")
    print("generate_structured se lo regresa al LLM para que lo corrija, hasta 2 veces.")

    print("\nSiguiente: uv run scripts/clase13/03_kappa.py")


if __name__ == "__main__":
    main()
