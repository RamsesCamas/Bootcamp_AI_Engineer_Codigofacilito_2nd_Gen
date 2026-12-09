"""Paso 2: el contrato. Lo que el código puede arreglar, lo arregla el código."""

import pytest

from clasificador import Clasificacion, RespuestaInvalida, interpretar

FACTURACION_MEDIA = Clasificacion(categoria="facturación", prioridad="media")
LIMPIA = '{"categoria": "facturación", "prioridad": "media"}'


@pytest.mark.parametrize(
    "texto",
    [
        LIMPIA,
        f"Claro. Esta es la clasificación: {LIMPIA}",
        f"```json\n{LIMPIA}\n```",
        '{"categoria": "Facturacion", "prioridad": "Media"}',
    ],
    ids=["limpia", "con-texto", "en-bloque", "mayusculas-sin-acento"],
)
def test_acepta_lo_que_el_codigo_puede_arreglar(texto):
    assert interpretar(texto) == FACTURACION_MEDIA


@pytest.mark.parametrize(
    "texto",
    [
        "No sé qué categoría es.",
        '{"categoria": "ventas", "prioridad": "media"}',
        '{"categoria": "facturación"}',
        '{"categoria": "facturación", "prioridad": }',
    ],
    ids=["sin-json", "categoria-inventada", "sin-prioridad", "json-roto"],
)
def test_rechaza_lo_que_no_cumple_el_contrato(texto):
    with pytest.raises(RespuestaInvalida):
        interpretar(texto)
