"""Paso 2: el LLM llega como parámetro. Con uno fijo o con semilla, el test no depende del
azar."""

from clasificador import Clasificacion, clasificar, construir_prompt
from llm import LLMFalso, LLMFijo

TICKET = "Me cobraron dos veces la factura de noviembre."
FACTURACION_MEDIA = Clasificacion(categoria="facturación", prioridad="media")


def test_el_prompt_lleva_el_ticket_y_las_categorias():
    prompt = construir_prompt(TICKET)
    assert TICKET in prompt
    for categoria in ["acceso", "facturación", "falla", "otro"]:
        assert categoria in prompt


def test_clasificar_usa_el_llm_que_le_pasan():
    llm = LLMFijo('{"categoria": "acceso", "prioridad": "alta"}')
    assert clasificar(TICKET, llm) == Clasificacion(categoria="acceso", prioridad="alta")
    assert llm.prompts == [construir_prompt(TICKET)]


def test_con_semilla_el_falso_repite_la_secuencia():
    prompt = construir_prompt(TICKET)
    uno, otro = LLMFalso(semilla=7), LLMFalso(semilla=7)
    primera = [uno.completar(prompt) for _ in range(20)]
    segunda = [otro.completar(prompt) for _ in range(20)]
    assert primera == segunda


def test_con_ruido_cambia_la_forma_pero_no_el_contenido():
    llm = LLMFalso(ruido=1.0, semilla=0)  # todas las respuestas llegan con otra forma
    assert all(clasificar(TICKET, llm) == FACTURACION_MEDIA for _ in range(30))
