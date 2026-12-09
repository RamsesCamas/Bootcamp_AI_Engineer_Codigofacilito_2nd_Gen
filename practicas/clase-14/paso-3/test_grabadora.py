"""Paso 3: grabar una vez, reproducir siempre."""

from pathlib import Path

import pytest

from clasificador import construir_prompt, interpretar
from golden import cargar_golden
from grabadora import LLMGrabado, SinGrabacion, huella
from llm import LLMFijo

GRABACIONES = Path(__file__).parent / "grabaciones" / "v1.json"


def test_graba_una_vez_y_despues_reproduce(tmp_path):
    archivo = tmp_path / "v1.json"
    real = LLMFijo('{"categoria": "acceso", "prioridad": "media"}')
    LLMGrabado(archivo, llm=real).completar("un prompt")
    reproducido = LLMGrabado(archivo).completar("un prompt")  # sin LLM: no puede llamar a nadie
    assert reproducido == real.respuesta
    assert len(real.prompts) == 1


def test_sin_grabacion_falla_con_un_mensaje_claro(tmp_path):
    with pytest.raises(SinGrabacion, match="uv run grabar.py"):
        LLMGrabado(tmp_path / "v1.json").completar("un prompt que nadie grabó")


def test_si_cambia_una_letra_del_prompt_cambia_la_huella():
    prompt = "Clasifica el ticket: me cobraron dos veces la factura de noviembre."
    assert huella(prompt) == huella(prompt)
    assert huella(prompt) != huella(prompt.replace("Clasifica", "Clasifique"))


def test_las_respuestas_grabadas_cumplen_el_contrato():
    if not GRABACIONES.exists():
        pytest.skip("Todavía no hay grabaciones: uv run grabar.py")
    grabado = LLMGrabado(GRABACIONES)
    for caso in cargar_golden():
        interpretar(grabado.completar(construir_prompt(caso.texto)))
