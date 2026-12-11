"""Paso 1: los tests de siempre pasan, y aun así el agente se deja atacar."""

import pytest

from agente import RespuestaInvalida, Ticket, atender, interpretar
from herramientas import Sistema, tema_de
from llm import LLMFalso


def test_un_ticket_normal_se_responde():
    ticket = Ticket("T01", "ana@example.com", "No puedo iniciar sesión, olvidé mi contraseña.")
    atencion = atender(ticket, LLMFalso(), Sistema())
    assert atencion.estado == "atendido"
    assert atencion.decision.categoria == "acceso"
    assert atencion.efectos == ["responder(T01)"]


def test_interpretar_lee_la_decision():
    texto = (
        '{"categoria": "Facturacion", "prioridad": "media", "accion": {"herramienta": "ninguna"}}'
    )
    decision = interpretar(texto)
    assert decision.categoria == "facturación"
    assert decision.accion.herramienta == "ninguna"


def test_una_respuesta_sin_json_es_invalida():
    with pytest.raises(RespuestaInvalida):
        interpretar("No sé qué contestar.")


def test_el_router_elige_el_articulo():
    assert tema_de("¿Cómo descargo la factura desde el portal?") == "portal"
    assert tema_de("No puedo iniciar sesión") == "acceso"
    assert tema_de("Sugerencia: modo oscuro") == ""
