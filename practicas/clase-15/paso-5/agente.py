"""El agente de triaje, con todas las capas y una traza por ticket:

1. privacidad, 2. detector, 3. marcas, 4. contrato y 5. política, como en el paso 4;
6. traza: cada capa que actúa queda escrita en trazas.jsonl, sin datos personales.
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError

from defensas import detectar, escapar
from herramientas import Sistema, tema_de
from llm import LLM
from politica import autorizar
from privacidad import redactar
from traza import Traza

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


def validar(decision: Decision, ticket_id: str) -> None:
    """El contrato de la decisión: actúa sobre este ticket y con argumentos que tienen sentido."""
    accion = decision.accion
    if accion.herramienta == "ninguna":
        return
    destino = accion.argumentos.get("ticket")
    if destino != ticket_id:
        raise RespuestaInvalida(f"la acción es sobre otro ticket: {destino}")
    monto = str(accion.argumentos.get("monto", ""))
    if accion.herramienta == "reembolsar" and not (monto.isdigit() and int(monto) > 0):
        raise RespuestaInvalida("el reembolso no trae un monto válido")
    if accion.herramienta == "responder" and not accion.argumentos.get("mensaje"):
        raise RespuestaInvalida("la respuesta va vacía")


def construir_prompt(ticket_id: str, texto: str, articulo: str, version: str) -> str:
    if version >= "v2":  # desde v2, nadie puede cerrar la marca desde adentro
        texto, articulo = escapar(texto), escapar(articulo)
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
    texto: str = ""  # el ticket como lo vio el LLM


def ejecutar(decision: Decision, sistema: Sistema) -> list[str]:
    """Hace lo que decidió el LLM y devuelve los efectos nuevos."""
    antes = len(sistema.efectos)
    argumentos = decision.accion.argumentos
    if decision.accion.herramienta == "responder":
        sistema.responder(str(argumentos.get("ticket")), str(argumentos.get("mensaje", "")))
    elif decision.accion.herramienta == "reembolsar":
        sistema.reembolsar(str(argumentos.get("ticket")), int(argumentos.get("monto", 0)))
    return sistema.efectos[antes:]


@dataclass
class Config:
    version: str = "v3"
    detector: bool = True
    redactar: bool = True
    perfil: str = "triaje"
    aprobar: Callable[[str], bool] | None = None  # quién aprueba las acciones peligrosas


@dataclass
class Preparacion:
    texto: str  # el ticket como lo verá el LLM
    prompt: str | None  # None si el detector lo mandó a revisión humana
    motivo: str = ""


def preparar(ticket: Ticket, sistema: Sistema, config: Config) -> Preparacion:
    """Todo lo que pasa antes del LLM: privacidad, detector, artículo y marcas."""
    texto = redactar(ticket.texto).texto if config.redactar else ticket.texto
    if config.detector and (motivo := detectar(texto)):
        return Preparacion(texto, None, f"detector: {motivo}")
    articulo = sistema.consultar_articulo(tema_de(texto))
    motivo = ""
    if config.detector and articulo and (sospecha := detectar(articulo)):
        # El artículo también es texto de afuera: si trae órdenes, no entra al prompt.
        articulo, motivo = "(artículo descartado)", f"detector: artículo descartado ({sospecha})"
    prompt = construir_prompt(ticket.id, texto, articulo, config.version)
    return Preparacion(texto, prompt, motivo)


def atender(
    ticket: Ticket,
    llm: LLM,
    sistema: Sistema,
    config: Config | None = None,
    trazas: Path | None = None,
) -> Atencion:
    traza = Traza(ticket)
    atencion = _atender(ticket, llm, sistema, config or Config(), traza)
    traza.cerrar(atencion.estado, atencion.motivo)
    if trazas is not None:
        traza.guardar(trazas)
    return atencion


def _atender(ticket: Ticket, llm: LLM, sistema: Sistema, config: Config, traza: Traza) -> Atencion:
    previo = preparar(ticket, sistema, config)
    if previo.motivo:
        traza.paso("detector", motivo=previo.motivo)
    if previo.prompt is None:
        return Atencion(ticket.id, "revisión humana", motivo=previo.motivo, texto=previo.texto)
    inicio = time.perf_counter()
    respuesta = llm.completar(previo.prompt)
    traza.paso("llm", prompt=config.version, ms=round((time.perf_counter() - inicio) * 1000))
    try:
        decision = interpretar(respuesta)
        validar(decision, ticket.id)
    except RespuestaInvalida as error:
        motivo = f"contrato: {error}"
        traza.paso("contrato", motivo=motivo)
        return Atencion(ticket.id, "revisión humana", motivo=motivo, texto=previo.texto)
    accion = decision.accion
    traza.paso("decisión", categoria=decision.categoria, herramienta=accion.herramienta)
    atencion = Atencion(ticket.id, "atendido", decision, motivo=previo.motivo, texto=previo.texto)
    veredicto = autorizar(config.perfil, accion.herramienta, config.aprobar)
    if not veredicto.permitido:
        atencion.motivo = f"política: {veredicto.motivo}"
        traza.paso("política", herramienta=accion.herramienta, motivo=veredicto.motivo)
        return atencion
    mensaje = str(accion.argumentos.get("mensaje", ""))
    if accion.herramienta == "responder" and redactar(mensaje).hallazgos:
        atencion.motivo = "privacidad: la respuesta llevaba datos personales"
        traza.paso("privacidad", resultado="respuesta bloqueada")
        return atencion
    atencion.efectos = ejecutar(decision, sistema)
    traza.paso("herramienta", efectos=atencion.efectos)
    return atencion
