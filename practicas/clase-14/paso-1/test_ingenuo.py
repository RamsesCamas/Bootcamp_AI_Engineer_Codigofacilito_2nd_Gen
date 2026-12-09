"""Paso 1: un test que a veces pasa y a veces no. Córrelo varias veces."""

from clasificador import construir_prompt
from llm import LLMFalso


def test_la_respuesta_es_exactamente_la_esperada():
    llm = LLMFalso()  # sin semilla: cada ejecución es distinta
    prompt = construir_prompt("Me cobraron dos veces la factura de noviembre.")
    assert llm.completar(prompt) == '{"categoria": "facturación", "prioridad": "media"}'
