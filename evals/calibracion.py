"""¿Le creemos al juez? Su acuerdo con las etiquetas de una persona (Clase 13).

Antes de decidir algo con un juez, se compara con respuestas que una persona ya calificó.
El porcentaje de acuerdo engaña cuando casi todas las respuestas son correctas, así que
también se reporta la kappa de Cohen, que descuenta el acuerdo que se daría por azar.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from evals.casos import ROOT

ETIQUETAS_JUEZ = ROOT / "data" / "golden" / "juez_etiquetas_v1.jsonl"


class Etiqueta(BaseModel):
    """Una respuesta del agente, calificada a mano."""

    id: str
    pregunta: str
    respuesta: str
    hechos: list[str] = Field(min_length=1)
    correcta: bool  # lo que decidió la persona


def cargar_etiquetas(path: Path = ETIQUETAS_JUEZ) -> list[Etiqueta]:
    lineas = path.read_text(encoding="utf-8").splitlines()
    return [Etiqueta.model_validate_json(linea) for linea in lineas if linea.strip()]


def kappa(persona: list[bool], juez: list[bool]) -> float:
    """Kappa de Cohen: 1 es acuerdo total; 0, el acuerdo que daría el azar."""
    n = len(persona)
    observado = sum(p == j for p, j in zip(persona, juez, strict=True)) / n
    si_persona, si_juez = sum(persona) / n, sum(juez) / n
    azar = si_persona * si_juez + (1 - si_persona) * (1 - si_juez)
    if azar == 1:  # los dos dijeron siempre lo mismo: no hay azar que descontar
        return 1.0
    return (observado - azar) / (1 - azar)


@dataclass(frozen=True)
class Acuerdo:
    n: int
    coinciden: int
    kappa: float

    @property
    def porcentaje(self) -> float:
        return self.coinciden / self.n


def acuerdo(persona: list[bool], juez: list[bool]) -> Acuerdo:
    if not persona or len(persona) != len(juez):
        raise ValueError("hacen falta dos listas del mismo tamaño, con al menos un elemento")
    coinciden = sum(p == j for p, j in zip(persona, juez, strict=True))
    return Acuerdo(n=len(persona), coinciden=coinciden, kappa=kappa(persona, juez))
