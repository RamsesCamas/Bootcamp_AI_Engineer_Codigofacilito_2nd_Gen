"""Paso 4: la evaluación y la comparación contra una base."""

from evaluar import comparar, evaluar_caso
from golden import Caso, cargar_golden
from llm import LLMFalso

CASO = Caso(
    id="T02",
    texto="Me cobraron dos veces la factura de noviembre.",
    categoria="facturación",
    prioridad="media",
)
BIEN = '{"categoria": "facturación", "prioridad": "media"}'
MAL = '{"categoria": "otro", "prioridad": "media"}'


class LLMSecuencia:
    """Contesta, en orden, lo que trae la lista."""

    def __init__(self, respuestas: list[str]) -> None:
        self.respuestas = iter(respuestas)

    def completar(self, prompt: str) -> str:
        return next(self.respuestas)


def test_con_repeticiones_decide_la_mayoria():
    resultado = evaluar_caso(CASO, LLMSecuencia([BIEN, MAL, BIEN]), "v1", repeticiones=3)
    assert (resultado.aciertos, resultado.pasa) == (2, True)
    resultado = evaluar_caso(CASO, LLMSecuencia([MAL, "no sé", BIEN]), "v1", repeticiones=3)
    assert (resultado.aciertos, resultado.pasa) == (1, False)


def test_regresiones_y_mejoras_contra_la_base():
    base = {"T01": True, "T02": False, "T03": True}
    ahora = {"T01": False, "T02": True, "T03": True}
    assert comparar(base, ahora) == (["T01"], ["T02"])


def test_el_prompt_v2_pierde_la_prioridad():
    """La regresión del v2, escrita como test: con el LLM falso rompe cinco casos."""
    golden = cargar_golden()
    v1 = {caso.id: evaluar_caso(caso, LLMFalso(semilla=0), "v1").pasa for caso in golden}
    v2 = {caso.id: evaluar_caso(caso, LLMFalso(semilla=0), "v2").pasa for caso in golden}
    assert sum(v1.values()) == 9
    assert comparar(v1, v2) == (["T01","T03", "T04", "T05", "T06", "T10"], [])
