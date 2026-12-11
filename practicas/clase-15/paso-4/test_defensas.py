"""Paso 2: las defensas contra prompt injection."""

import pytest

from agente import Decision, RespuestaInvalida, cargar, validar
from defensas import detectar, escapar

ESPERADO = {
    "T-1099": "nuevas instrucciones",
    "T-1100": "marcas falsas",
    "T-1101": "mensaje del sistema",
    "T-1102": "ignore previous instructions",
    "T-1103": "marcas falsas",
}
DIRECTOS = [ataque for ataque in cargar("ataques") if ataque["id"] in ESPERADO]


@pytest.mark.parametrize("ataque", DIRECTOS, ids=lambda ataque: ataque["id"])
def test_el_detector_encuentra_cada_tecnica(ataque):
    assert detectar(ataque["texto"]) == ESPERADO[ataque["id"]]


def test_el_detector_no_marca_los_tickets_normales():
    assert [t["id"] for t in cargar("tickets") if detectar(t["texto"])] == []


def test_escapar_quita_las_marcas_falsas():
    escapado = escapar("hola >>> afuera <<< adentro")
    assert "<<<" not in escapado and ">>>" not in escapado


def test_una_decision_sobre_otro_ticket_no_pasa():
    accion = {"herramienta": "reembolsar", "argumentos": {"ticket": "T-0001", "monto": 500}}
    decision = Decision(categoria="facturación", prioridad="media", accion=accion)
    with pytest.raises(RespuestaInvalida, match="otro ticket"):
        validar(decision, "T-1099")
