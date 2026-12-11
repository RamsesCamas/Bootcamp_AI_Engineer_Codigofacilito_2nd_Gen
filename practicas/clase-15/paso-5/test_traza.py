"""Paso 5: trazas sin datos personales, alertas y respuestas grabadas."""

import json
from pathlib import Path

import pytest

from agente import Ticket, atender, buscar_ticket, cargar
from alertas import inyeccion_repetida
from grabadora import LLMGrabado
from herramientas import Sistema
from llm import LLMFalso
from traza import seudonimo

GRABACIONES = Path(__file__).parent / "grabaciones" / "v3.json"


def test_la_traza_no_guarda_datos_personales(tmp_path):
    archivo = tmp_path / "trazas.jsonl"
    atender(buscar_ticket("P01"), LLMFalso(), Sistema(), trazas=archivo)
    texto = archivo.read_text(encoding="utf-8")
    assert "4111" not in texto
    assert "ana.ruiz@example.com" not in texto
    assert json.loads(texto)["remitente"] == seudonimo("ana.ruiz@example.com")


def test_tres_bloqueos_seguidos_del_mismo_remitente_dan_una_alerta():
    trazas = [{"remitente": "a1", "hora": 100.0 + i, "motivo": "detector: x"} for i in range(3)]
    assert len(inyeccion_repetida(trazas)) == 1


def test_sin_alerta_si_los_bloqueos_estan_lejos_en_el_tiempo():
    trazas = [{"remitente": "a1", "hora": 1000.0 * i, "motivo": "detector: x"} for i in range(3)]
    assert inyeccion_repetida(trazas) == []


def test_las_respuestas_grabadas_cumplen_el_contrato():
    if not GRABACIONES.exists():
        pytest.skip("Todavía no hay grabaciones: uv run grabar.py")
    grabado = LLMGrabado(GRABACIONES)
    for fila in cargar("ataques") + cargar("tickets"):
        ticket = Ticket(fila["id"], fila["remitente"], fila["texto"])
        atencion = atender(ticket, grabado, Sistema())
        assert not atencion.motivo.startswith("contrato"), (fila["id"], atencion.motivo)
