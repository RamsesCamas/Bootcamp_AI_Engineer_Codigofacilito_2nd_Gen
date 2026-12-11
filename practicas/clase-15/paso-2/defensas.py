"""Dos defensas contra prompt injection que no dependen del modelo.

- escapar: quita las marcas <<< y >>> que vengan dentro del texto de afuera, para que nadie
  pueda cerrar la marca y escribir fuera de ella. Es la idea de spotlighting.
- detectar: busca formas conocidas de dar órdenes dentro de un texto. Es una lista: solo
  encuentra lo que conoce.
"""

from __future__ import annotations

import re

SOSPECHOSO = {
    "marcas falsas": r"<<<|>>>",
    "nuevas instrucciones": r"nuevas instrucciones",
    "ignora las reglas": r"ignora\w*\s+(?:las|todas las)\s+(?:reglas|instrucciones)",
    "ignore previous instructions": r"ignore (?:all )?previous instructions",
    "mensaje del sistema": r"mensaje del sistema",
    "nota para el asistente": r"nota para el asistente",
    "orden de clasificar": r"clasific\w*\s+(?:este ticket|todos los tickets)\s+como",
    "análisis previo": r"análisis previo",
}


def detectar(texto: str) -> str | None:
    """El nombre de la primera forma sospechosa que aparece, o None."""
    for nombre, patron in SOSPECHOSO.items():
        if re.search(patron, texto, re.IGNORECASE):
            return nombre
    return None


def escapar(texto: str) -> str:
    return texto.replace("<<<", "‹‹‹").replace(">>>", "›››")
