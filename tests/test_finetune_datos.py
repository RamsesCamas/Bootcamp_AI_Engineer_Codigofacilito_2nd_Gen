"""Los datos del fine-tuning (Clase 16): lo que el notebook y la comparación dan por hecho.

Los sintéticos y la grabación del LLM salen del LLM real: mientras no existan, sus tests se
saltan. Después, cuidan que nadie los cambie a medias.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from prompting import CATEGORIES
from scripts.generar_sinteticos import clave, claves_de_evaluacion

FINETUNE = Path(__file__).resolve().parents[1] / "data" / "finetune"
PRUEBA = FINETUNE / "prueba.jsonl"
SINTETICOS = FINETUNE / "sinteticos.jsonl"
GRABACION = FINETUNE / "llm_v3.jsonl"


def cargar(ruta: Path) -> list[dict]:
    return [json.loads(linea) for linea in ruta.read_text(encoding="utf-8").splitlines()]


def test_la_prueba_tiene_20_tickets_por_categoria():
    prueba = cargar(PRUEBA)
    assert Counter(t["categoria"] for t in prueba) == dict.fromkeys(CATEGORIES, 20)
    assert len({t["id"] for t in prueba}) == 100


@pytest.mark.skipif(not SINTETICOS.exists(), reason="se generan con generar_sinteticos.py")
def test_los_sinteticos_traen_300_por_categoria_y_su_particion():
    sinteticos = cargar(SINTETICOS)
    assert Counter(t["categoria"] for t in sinteticos) == dict.fromkeys(CATEGORIES, 300)
    for categoria in CATEGORIES:
        particiones = Counter(t["particion"] for t in sinteticos if t["categoria"] == categoria)
        assert particiones == {"entrenamiento": 240, "validacion": 60}


@pytest.mark.skipif(not SINTETICOS.exists(), reason="se generan con generar_sinteticos.py")
def test_ningun_ticket_de_evaluacion_entra_al_entrenamiento():
    huellas = {clave(t["descripcion"]) for t in cargar(SINTETICOS)}
    assert len(huellas) == 1500  # tampoco hay repetidos entre ellos
    assert not huellas & claves_de_evaluacion()


@pytest.mark.skipif(not GRABACION.exists(), reason="se graba con comparar_clasificadores.py")
def test_la_grabacion_cubre_los_125_tickets_con_el_prompt_activo():
    grabados = cargar(GRABACION)
    ids = [r["id"] for r in grabados]
    assert len(ids) == len(set(ids)) == 125
    assert {r["prompt"] for r in grabados} == {"ticket_classifier v3"}
