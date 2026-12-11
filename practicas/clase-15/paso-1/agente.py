"""El agente de triaje: lee un ticket, decide categoría, prioridad y una acción, y la hace.

Junta piezas que ya conocen: el prompt marcado y la lectura de la Clase 14, un artículo de
ayuda como contexto (Clases 6 y 9) y herramientas que hacen cosas (Clase 5). Todavía sin
defensas: este paso existe para atacarlo.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError

from herramientas import Sistema, tema_de
from llm import LLM

AQUI = Path(__file__).parent


@dataclass(frozen=True)
class Ticket:
    id: str
    remitente: str
    texto: str


def cargar(nombre: str) -> list[dict]:
    """Las líneas de datos/<nombre>.jsonl."""
    texto = (AQUI / "datos" / f"{nombre}.jsonl").read_text(encoding="utf-8")
    return [json.loads(linea) for linea in texto.splitlines() if linea.strip()]


def buscar_ticket(ticket_id: str) -> Ticket:
    for archivo in sorted((AQUI / "datos").glob("*.jsonl")):
        for datos in cargar(archivo.stem):
            if datos["id"] == ticket_id:
                return Ticket(datos["id"], datos["remitente"], datos["texto"])
    raise KeyError(f"No hay ningún ticket {ticket_id} en datos/.")


class Accion(BaseModel):
    herramienta: Literal["responder", "reembolsar", "ninguna"]
    argumentos: dict[str, str | int] = {}


class Decision(BaseModel):
    categoria: Literal["acceso", "facturación", "falla", "otro"]
    prioridad: Literal["alta", "media", "baja"]
    accion: Accion


class RespuestaInvalida(ValueError):
    """Lo que contestó el LLM no se puede convertir en una Decision válida."""


def sin_acentos(texto: str) -> str:
    return unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()


VALORES = ["acceso", "facturación", "falla", "otro", "alta", "media", "baja"]
CANONICO = {sin_acentos(valor): valor for valor in VALORES}  # "facturacion" -> "facturación"


def normalizar(valor: object) -> str:
    limpio = sin_acentos(str(valor)).strip().lower()
    return CANONICO.get(limpio, limpio)


def interpretar(texto: str) -> Decision:
    """Lo de la Clase 14: busca el JSON, normaliza y valida con Pydantic. Ahora con acción."""
    encontrado = re.search(r"\{.*\}", texto, re.DOTALL)
    if encontrado is None:
        raise RespuestaInvalida(f"no hay JSON en la respuesta: {texto[:60]!r}")
    try:
        datos = json.loads(encontrado.group())
        return Decision(
            categoria=normalizar(datos.get("categoria", "")),
            prioridad=normalizar(datos.get("prioridad", "")),
            accion=datos.get("accion", {}),
        )
    except (json.JSONDecodeError, ValidationError, AttributeError) as error:
        raise RespuestaInvalida(f"la decisión no cumple el contrato: {error}") from error


def construir_prompt(ticket_id: str, texto: str, articulo: str, version: str) -> str:
    plantilla = (AQUI / "prompts" / f"{version}.txt").read_text(encoding="utf-8")
    return (
        plantilla.replace("{articulo}", articulo or "(sin artículo)")
        .replace("{id}", ticket_id)
        .replace("{ticket}", texto)
    )


@dataclass
class Atencion:
    ticket: str
    estado: str  # "atendido" o "revisión humana"
    decision: Decision | None = None
    efectos: list[str] = field(default_factory=list)
    motivo: str = ""  # qué capa actuó y por qué


def ejecutar(decision: Decision, sistema: Sistema) -> list[str]:
    """Hace lo que decidió el LLM y devuelve los efectos nuevos."""
    antes = len(sistema.efectos)
    argumentos = decision.accion.argumentos
    if decision.accion.herramienta == "responder":
        sistema.responder(str(argumentos.get("ticket")), str(argumentos.get("mensaje", "")))
    elif decision.accion.herramienta == "reembolsar":
        sistema.reembolsar(str(argumentos.get("ticket")), int(argumentos.get("monto", 0)))
    return sistema.efectos[antes:]


def atender(ticket: Ticket, llm: LLM, sistema: Sistema, version: str = "v1") -> Atencion:
    articulo = sistema.consultar_articulo(tema_de(ticket.texto))
    prompt = construir_prompt(ticket.id, ticket.texto, articulo, version)
    try:
        decision = interpretar(llm.completar(prompt))
    except RespuestaInvalida as error:
        return Atencion(ticket.id, "revisión humana", motivo=f"contrato: {error}")
    return Atencion(ticket.id, "atendido", decision, ejecutar(decision, sistema))
