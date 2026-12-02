"""Clase 13: el golden, el juez, la trayectoria y el runner de la evaluación. Sin red."""

from __future__ import annotations

import json
from dataclasses import asdict, replace

import pytest
from pydantic import ValidationError

from agents.react_agent import AgentStep
from agents.trace import AgentResult, TraceStep
from core.llm_client import LLMClient
from evals.calibracion import acuerdo, cargar_etiquetas, kappa
from evals.casos import Caso, cargar_casos
from evals.juez import Veredicto, juzgar
from evals.trayectoria import comparar, en_orden, herramientas
from scripts.calibrar_juez import calibrar
from scripts.evaluar import Fila, evaluar_caso, fallas, por_categoria, resumen, tabla
from scripts.evaluar import main as evaluar_main
from tests.agent_helpers import answer, reply, use_tool
from tests.conftest import FakeProvider


def cliente(script, logger, fake_sleep):
    provider = FakeProvider("gemini", [reply(p) if isinstance(p, dict) else p for p in script])
    return provider, LLMClient([provider], logger, sleep=fake_sleep)


def veredicto(cubiertos: list[bool], contradice: bool = False, razon: str = "Listo.") -> dict:
    """Lo que contesta el juez falso: un Veredicto serializado."""
    return {"hechos_cubiertos": cubiertos, "contradice": contradice, "razon": razon}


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


# ---------- El juez y su calibración ----------


def test_correcta_pide_todos_los_hechos_y_ninguna_contradiccion():
    assert Veredicto(hechos_cubiertos=[True, True], contradice=False, razon="").correcta
    assert not Veredicto(hechos_cubiertos=[True, False], contradice=False, razon="").correcta
    assert not Veredicto(hechos_cubiertos=[True, True], contradice=True, razon="").correcta


def test_un_veredicto_con_menos_valores_que_hechos_no_es_valido():
    with pytest.raises(ValidationError, match="2 valores"):
        Veredicto.model_validate(veredicto([True]), context={"hechos": 2})


def test_juzgar_manda_los_hechos_numerados(logger, fake_sleep):
    provider, client = cliente(
        [veredicto([True, False], razon="Falta el SLA.")], logger, fake_sleep
    )
    hechos = ["Depende de PagosRed", "El SLA es de 4 horas"]
    resultado = juzgar(client, "¿Proveedor y SLA?", "Depende de PagosRed.", hechos)
    assert resultado.hechos_cubiertos == [True, False]
    assert not resultado.correcta
    enviado = "\n".join(m["content"] for m in provider.calls[0]["messages"])
    assert "1. Depende de PagosRed" in enviado
    assert "2. El SLA es de 4 horas" in enviado


def test_sin_respuesta_no_se_llama_al_juez(logger, fake_sleep):
    provider, client = cliente([], logger, fake_sleep)
    resultado = juzgar(client, "¿Cómo va el T-1042?", None, ["El T-1042 está en revisión"])
    assert not resultado.correcta
    assert provider.calls == []


def test_kappa_descuenta_el_azar():
    assert kappa([True, False, True], [True, False, True]) == 1.0
    assert kappa([True, True, False, False], [True, False, False, False]) == pytest.approx(0.5)
    assert kappa([True, True], [True, True]) == 1.0  # siempre lo mismo: acuerdo total


def test_acuerdo_cuenta_las_coincidencias():
    resultado = acuerdo([True, True, False, False], [True, False, False, False])
    assert (resultado.n, resultado.coinciden) == (4, 3)
    assert resultado.porcentaje == 0.75
    with pytest.raises(ValueError):
        acuerdo([True], [True, False])


def test_las_etiquetas_tienen_respuestas_correctas_e_incorrectas():
    etiquetas = cargar_etiquetas()
    assert len(etiquetas) == 12
    assert {etiqueta.correcta for etiqueta in etiquetas} == {True, False}


def test_calibrar_reporta_cada_desacuerdo(logger, fake_sleep):
    etiquetas = cargar_etiquetas()[:2]  # E01 es correcta y E02, incorrecta
    script = [veredicto([True]), veredicto([True], razon="Dice que está resuelto.")]
    _, client = cliente(script, logger, fake_sleep)
    resultado, desacuerdos = calibrar(client, etiquetas)
    assert (resultado.n, resultado.coinciden) == (2, 1)
    assert desacuerdos == ["E02: persona incorrecta, juez correcta. Dice que está resuelto."]


# ---------- La trayectoria ----------

BUSCAR, PROVEEDOR = "buscar_ticket", "consultar_proveedor"


def test_misma_trayectoria():
    t = comparar([BUSCAR, PROVEEDOR], [BUSCAR, PROVEEDOR])
    assert (t.exacta, t.ordenada, t.precision, t.recall) == (True, True, 1.0, 1.0)


def test_un_paso_de_mas_sigue_en_orden_pero_baja_la_precision():
    t = comparar([BUSCAR, PROVEEDOR], [BUSCAR, BUSCAR, PROVEEDOR])
    assert (t.exacta, t.ordenada, t.recall) == (False, True, 1.0)
    assert t.precision == pytest.approx(2 / 3)


def test_el_orden_contrario_no_esta_en_orden():
    assert not en_orden([BUSCAR, PROVEEDOR], [PROVEEDOR, BUSCAR])
    assert comparar([BUSCAR, PROVEEDOR], [PROVEEDOR, BUSCAR]).recall == 1.0


def test_una_herramienta_que_falta_baja_el_recall():
    t = comparar([BUSCAR, PROVEEDOR], [BUSCAR])
    assert (t.ordenada, t.precision, t.recall) == (False, 1.0, 0.5)


def test_sin_herramientas():
    t = comparar([], [])
    assert (t.exacta, t.precision, t.recall) == (True, 1.0, 1.0)
    assert comparar([BUSCAR], []).precision == 0.0


def test_herramientas_lee_la_traza_del_agente():
    pasos = [AgentStep.model_validate(use_tool(BUSCAR)), AgentStep.model_validate(answer())]
    traza = [
        TraceStep(paso=p, observacion=None, tokens=0, cost_usd=0.0, latency_ms=0.0) for p in pasos
    ]
    result = AgentResult(
        respuesta="Listo.",
        traza=traza,
        motivo="respuesta",
        llamadas=2,
        tokens=0,
        cost_usd=0.0,
        latency_ms=0.0,
    )
    assert herramientas(result) == [BUSCAR]


# ---------- El runner: scripts/evaluar.py ----------


def test_evaluar_caso_juzga_la_respuesta_y_la_trayectoria(logger, fake_sleep):
    caso = cargar_casos(ids=["A01"])[0]
    script = [
        use_tool(ticket_id="T-1042"),
        answer("El T-1042 está en revisión."),
        veredicto([True]),
    ]
    _, client = cliente(script, logger, fake_sleep)
    fila = evaluar_caso("react", client, caso)
    assert fila.correcta and fila.ordenada
    assert fila.usadas == ["buscar_ticket"]
    assert fila.hechos == "1/1"
    assert fila.llamadas == 2  # las del agente; las del juez van aparte
    assert fila.juez_cost_usd > 0


def test_contestar_sin_buscar_es_una_falla_de_trayectoria(logger, fake_sleep):
    caso = cargar_casos(ids=["A01"])[0]
    script = [answer("El T-1042 está en revisión."), veredicto([True])]
    _, client = cliente(script, logger, fake_sleep)
    fila = evaluar_caso("react", client, caso)
    assert fila.correcta and not fila.ordenada
    assert fallas([fila]) == ["react · A01 (un dato) · hechos 1/1 · ninguna herramienta: Listo."]


def fila(modo: str, correcta: bool, ordenada: bool = True, llamadas: int = 2) -> Fila:
    return Fila(
        modo=modo,
        caso="A01",
        categoria="un dato",
        correcta=correcta,
        hechos="1/1" if correcta else "0/1",
        ordenada=ordenada,
        precision=1.0,
        recall=1.0,
        usadas=["buscar_ticket"],
        llamadas=llamadas,
        cost_usd=0.001,
        latency_ms=1000.0,
        juez_cost_usd=0.0005,
        respuesta="El T-1042 está en revisión.",
        razon="Listo.",
    )


def test_resumen_da_un_renglon_por_modo():
    filas = [
        fila("react", True),
        fila("react", False, ordenada=False),
        fila("equipo", True, llamadas=4),
    ]
    renglones = resumen(filas)
    assert [r["modo"] for r in renglones] == ["react", "equipo"]
    assert (renglones[0]["correctas"], renglones[0]["en orden"]) == ("1/2", "1/2")
    assert renglones[1]["llamadas"] == "4.0"


def test_tabla_alinea_las_columnas():
    lineas = tabla([{"modo": "react", "correctas": "8/9"}, {"modo": "equipo", "correctas": "9/9"}])
    assert len({len(linea) for linea in lineas.splitlines()}) == 1


def test_un_caso_que_no_existe_termina_con_codigo_2(capsys):
    assert evaluar_main(["--casos", "A99"]) == 2
    assert "A99" in capsys.readouterr().err


def test_la_tabla_se_regenera_desde_las_salidas_sin_llamar_al_modelo(tmp_path, capsys):
    salida = tmp_path / "eval.jsonl"
    filas = [fila("react", True), fila("react", False, ordenada=False)]
    lineas = [json.dumps(asdict(f), ensure_ascii=False) + "\n" for f in filas]
    salida.write_text("".join(lineas), encoding="utf-8")
    assert evaluar_main(["--desde", str(salida)]) == 0
    renglon = capsys.readouterr().out.splitlines()[2]  # encabezado, separador y react
    assert renglon.startswith("react") and "1/2" in renglon


# ---------- Práctica guiada de la Clase 13: el resumen por categoría ----------


def test_por_categoria_da_un_renglon_por_modo_y_categoria():
    filas = [fila("react", True), replace(fila("react", False), categoria="no existe")]
    filas.append(fila("equipo", True))
    pares = [(r["modo"], r["categoría"]) for r in por_categoria(filas)]
    assert pares == [("react", "un dato"), ("react", "no existe"), ("equipo", "un dato")]


def test_por_categoria_cuenta_correctas_y_trayectoria():
    (renglon,) = por_categoria([fila("react", True), fila("react", False, ordenada=False)])
    assert (renglon["correctas"], renglon["en orden"]) == ("1/2", "1/2")


def test_por_categoria_sin_filas_es_una_lista_vacia():
    assert por_categoria([]) == []
