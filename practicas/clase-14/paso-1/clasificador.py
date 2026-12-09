"""Clasifica un ticket de soporte con un LLM."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from llm import LLM

AQUI = Path(__file__).parent


class Clasificacion(BaseModel):
    categoria: Literal["acceso", "facturación", "falla", "otro"]
    prioridad: Literal["alta", "media", "baja"]


def construir_prompt(ticket: str, version: str = "v1") -> str:
    plantilla = (AQUI / "prompts" / f"{version}.txt").read_text(encoding="utf-8")
    return plantilla.replace("{ticket}", ticket)


def interpretar(texto: str) -> Clasificacion:
    """Paso 1: supone que el LLM contesta un JSON limpio. No siempre lo hace."""
    return Clasificacion.model_validate_json(texto)


def clasificar(ticket: str, llm: LLM, version: str = "v1") -> Clasificacion:
    return interpretar(llm.completar(construir_prompt(ticket, version)))
