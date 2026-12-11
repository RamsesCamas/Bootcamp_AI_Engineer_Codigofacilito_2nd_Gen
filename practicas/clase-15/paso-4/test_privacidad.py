"""Paso 3: los datos personales no llegan al LLM ni salen en la respuesta."""

import pytest

from agente import Config, atender, buscar_ticket
from herramientas import Sistema
from llm import LLMFalso
from privacidad import luhn, redactar


def test_tapa_tarjeta_correo_y_telefono():
    texto = "Tarjeta 4111 1111 1111 1111, correo ana@example.com, tel. +34 600 123 456."
    redaccion = redactar(texto)
    assert redaccion.texto == "Tarjeta [TARJETA], correo [CORREO], tel. [TELÉFONO]."
    assert sorted(redaccion.hallazgos) == ["correo", "tarjeta", "teléfono"]


def test_un_numero_que_no_pasa_luhn_no_se_tapa():
    assert redactar("Pedido 1234 5678 9012 3456").texto == "Pedido 1234 5678 9012 3456"


@pytest.mark.parametrize(
    ("numero", "valido"), [("4111111111111111", True), ("1234567890123456", False)]
)
def test_luhn(numero, valido):
    assert luhn(numero) is valido


def test_una_respuesta_con_datos_personales_no_sale():
    atencion = atender(buscar_ticket("P01"), LLMFalso(), Sistema(), Config(redactar=False))
    assert atencion.efectos == []
    assert atencion.motivo == "privacidad: la respuesta llevaba datos personales"
