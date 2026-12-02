"""Clase 13: el golden, el juez, la trayectoria y el runner de la evaluación. Sin red."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from evals.casos import Caso, cargar_casos

# ---------- El golden ----------


def test_el_golden_tiene_diez_casos_con_su_fuente():
    casos = cargar_casos()
    assert len(casos) == 10
    assert len({caso.id for caso in casos}) == 10
    assert all(caso.hechos and caso.fuente for caso in casos)
    assert [caso.herramientas for caso in casos if caso.categoria == "fuera de alcance"] == [[]]


def test_cargar_casos_filtra_por_id():
    casos = cargar_casos(ids=["A05", "A01"])
    assert [caso.id for caso in casos] == ["A01", "A05"]  # en el orden del golden


def test_un_id_que_no_existe_es_un_error():
    with pytest.raises(ValueError, match="A99"):
        cargar_casos(ids=["A01", "A99"])


def test_ids_repetidos_son_un_error(tmp_path):
    caso = Caso(id="X1", categoria="c", pregunta="p", hechos=["h"], herramientas=[], fuente="f")
    golden = tmp_path / "golden.jsonl"
    golden.write_text(caso.model_dump_json() + "\n" + caso.model_dump_json() + "\n")
    with pytest.raises(ValueError, match="X1"):
        cargar_casos(golden)


def test_un_caso_sin_hechos_no_es_valido():
    with pytest.raises(ValidationError):
        Caso(id="X1", categoria="c", pregunta="p", hechos=[], herramientas=[], fuente="f")
