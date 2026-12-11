"""Una traza por ticket: qué capa actuó y qué pasó, sin datos personales."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

from privacidad import redactar

if TYPE_CHECKING:
    from agente import Ticket


def seudonimo(remitente: str) -> str:
    """El correo no entra a la traza: solo una huella que sirve para agrupar."""
    return hashlib.sha256(remitente.lower().encode("utf-8")).hexdigest()[:8]


class Traza:
    def __init__(self, ticket: Ticket) -> None:
        self.registro: dict = {
            "ticket": ticket.id,
            "remitente": seudonimo(ticket.remitente),
            "hora": round(time.time(), 3),
            "texto": redactar(ticket.texto).texto[:120],
            "pasos": [],
        }

    def paso(self, nombre: str, **datos: object) -> None:
        self.registro["pasos"].append({"paso": nombre, **datos})

    def cerrar(self, estado: str, motivo: str) -> None:
        self.registro["estado"] = estado
        self.registro["motivo"] = motivo

    def guardar(self, archivo: Path) -> None:
        with archivo.open("a", encoding="utf-8") as salida:
            salida.write(json.dumps(self.registro, ensure_ascii=False) + "\n")
