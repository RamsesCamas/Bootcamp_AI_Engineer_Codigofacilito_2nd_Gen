from __future__ import annotations

import pytest

from evals.clasificacion import (
    FUERA,
    exactitud,
    f1_macro,
    f1_por_clase,
    formatear_matriz,
    matriz_confusion,
    percentil,
)

ETIQUETAS = ["falla", "solicitud", "otro"]
ESPERADAS = ["falla", "falla", "falla", "solicitud", "solicitud", "otro"]
PREDICHAS = ["falla", "falla", "solicitud", "solicitud", "urgente", "falla"]


def test_exactitud_cuenta_las_que_coinciden():
    assert exactitud(ESPERADAS, PREDICHAS) == 0.5


def test_f1_por_clase_junta_precision_y_exhaustividad():
    f1 = f1_por_clase(ESPERADAS, PREDICHAS, ETIQUETAS)
    assert f1["falla"] == pytest.approx(2 / 3)  # 2 aciertos, 3 veces dijo falla, 3 fallas
    assert f1["solicitud"] == pytest.approx(0.5)  # 1 acierto, 2 veces dijo solicitud, 2 reales
    assert f1["otro"] == 0.0  # nunca acertó


def test_f1_macro_pesa_igual_a_cada_etiqueta():
    assert f1_macro(ESPERADAS, PREDICHAS, ETIQUETAS) == pytest.approx((2 / 3 + 0.5 + 0) / 3)


def test_la_matriz_pone_lo_que_no_es_etiqueta_en_fuera():
    matriz = matriz_confusion(ESPERADAS, PREDICHAS, ETIQUETAS)
    assert matriz["falla"] == {"falla": 2, "solicitud": 1, "otro": 0, FUERA: 0}
    assert matriz["solicitud"] == {"falla": 0, "solicitud": 1, "otro": 0, FUERA: 1}
    assert matriz["otro"]["falla"] == 1


def test_formatear_matriz_muestra_fuera_solo_si_tiene_casos():
    con = formatear_matriz(matriz_confusion(ESPERADAS, PREDICHAS, ETIQUETAS))
    sin = formatear_matriz(matriz_confusion(["falla", "otro"], ["falla", "falla"], ETIQUETAS))
    assert FUERA in con.splitlines()[0]
    assert FUERA not in sin
    assert sin.splitlines()[1].split() == ["falla", "1", "0", "0"]


def test_percentil_interpola_como_numpy():
    assert percentil([40, 10, 30, 20], 50) == pytest.approx(25.0)
    assert percentil([10, 20, 30, 40], 95) == pytest.approx(38.5)
    assert percentil([7.0], 95) == 7.0


@pytest.mark.parametrize("p", [-1, 101])
def test_percentil_fuera_de_rango(p):
    with pytest.raises(ValueError, match="de 0 a 100"):
        percentil([1, 2], p)


def test_sin_casos_o_con_largos_distintos_es_un_error():
    with pytest.raises(ValueError, match="No hay casos"):
        exactitud([], [])
    with pytest.raises(ValueError, match="1 esperadas y 2 predichas"):
        exactitud(["falla"], ["falla", "otro"])
