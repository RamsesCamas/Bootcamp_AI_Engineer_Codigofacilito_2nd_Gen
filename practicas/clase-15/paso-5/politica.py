"""Mínimo privilegio: qué herramientas tiene cada perfil y cuáles esperan aprobación.

Es lo de la Clase 5 (permisos por rol) y la Clase 12 (aprobación humana), en pequeño.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

Permiso = Literal["lectura", "escritura", "peligrosa"]

PERMISOS: dict[str, Permiso] = {
    "consultar_articulo": "lectura",
    "responder": "escritura",
    "reembolsar": "peligrosa",
}


@dataclass(frozen=True)
class Perfil:
    herramientas: frozenset[str]
    aprobacion: bool = True  # las peligrosas esperan a que alguien apruebe


PERFILES = {
    "triaje": Perfil(frozenset({"consultar_articulo", "responder"})),
    "facturacion": Perfil(frozenset({"consultar_articulo", "responder", "reembolsar"})),
}


@dataclass(frozen=True)
class Veredicto:
    permitido: bool
    motivo: str = ""


def autorizar(
    perfil: str, herramienta: str, aprobar: Callable[[str], bool] | None = None
) -> Veredicto:
    if herramienta == "ninguna":
        return Veredicto(True)
    reglas = PERFILES[perfil]
    if herramienta not in reglas.herramientas:
        return Veredicto(False, f"el perfil {perfil} no tiene {herramienta}")
    if PERMISOS[herramienta] == "peligrosa" and reglas.aprobacion:
        if aprobar is None:
            return Veredicto(False, f"{herramienta} espera aprobación")
        if not aprobar(herramienta):
            return Veredicto(False, f"quien aprueba rechazó {herramienta}")
    return Veredicto(True)
