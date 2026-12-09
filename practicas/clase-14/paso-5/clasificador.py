"""Clasifica un ticket de soporte con un LLM y valida lo que contesta."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError

from llm import LLM

AQUI = Path(__file__).parent


class Clasificacion(BaseModel):
    categoria: Literal["acceso", "facturación", "falla", "otro"]
    prioridad: Literal["alta", "media", "baja"]


class RespuestaInvalida(ValueError):
    """Lo que contestó el LLM no se puede convertir en una Clasificacion."""


def construir_prompt(ticket: str, version: str = "v1") -> str:
    plantilla = (AQUI / "prompts" / f"{version}.txt").read_text(encoding="utf-8")
    return plantilla.replace("{ticket}", ticket)


def sin_acentos(texto: str) -> str:
    return unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()


VALORES = ["acceso", "facturación", "falla", "otro", "alta", "media", "baja"]
CANONICO = {sin_acentos(valor): valor for valor in VALORES}  # "facturacion" -> "facturación"


def normalizar(valor: object) -> str:
    limpio = sin_acentos(str(valor)).strip().lower()
    return CANONICO.get(limpio, limpio)


def interpretar(texto: str) -> Clasificacion:
    """Convierte la respuesta del LLM en una Clasificacion o falla con un mensaje claro.

    Arregla lo que el código puede arreglar: texto alrededor del JSON, un bloque de código y
    mayúsculas o acentos en los valores. Todo lo demás es una RespuestaInvalida.
    """
    encontrado = re.search(r"\{.*\}", texto, re.DOTALL)
    if encontrado is None:
        raise RespuestaInvalida(f"No hay JSON en la respuesta: {texto[:60]!r}")
    try:
        datos = json.loads(encontrado.group())
    except json.JSONDecodeError as error:
        raise RespuestaInvalida(f"JSON mal formado: {error}") from error
    campos = ("categoria", "prioridad")
    valores = {campo: normalizar(datos.get(campo, "")) for campo in campos}
    try:
        return Clasificacion(**valores)
    except ValidationError as error:
        raise RespuestaInvalida(f"Valores fuera del contrato: {valores}") from error


def clasificar(ticket: str, llm: LLM, version: str = "v1") -> Clasificacion:
    return interpretar(llm.completar(construir_prompt(ticket, version)))
