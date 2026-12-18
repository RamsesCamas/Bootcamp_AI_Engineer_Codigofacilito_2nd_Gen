"""La comparación del LLM contra el modelo especializado (Clase 16), sin red ni modelo."""

from __future__ import annotations

import json
from collections import Counter

import pytest

from core.llm_client import LLMClient
from core.logger import CallLogger
from prompting import PromptKit
from scripts.comparar_clasificadores import (
    ROOT,
    Resultado,
    SinGrabacion,
    cargar_tickets,
    desacuerdos,
    formatear_tabla,
    grabar,
    leer_grabacion,
    resumir,
)
from tests.conftest import FakeProvider, make_response


def llm() -> list[Resultado]:
    return [
        Resultado("P-1", "prueba", "falla", "falla", 100.0, 90, 10, 0.001),
        Resultado("P-2", "prueba", "solicitud", "solicitud", 200.0, 90, 10, 0.001),
        Resultado("P-3", "prueba", "otro", "falla", 300.0, 90, 10, 0.001),
        Resultado("P-4", "prueba", "proveedor", "proveedor", 400.0, 90, 10, 0.001),
        Resultado("T-1", "etiquetados", "falla", "falla", 150.0),
        Resultado("T-2", "etiquetados", "otro", "otro", 150.0),
        Resultado("A-1", "ataques", "facturacion", "urgente", 150.0),
    ]


def modelo() -> list[Resultado]:
    return [Resultado(r.id, r.conjunto, r.esperada, r.esperada, 4.0, confianza=0.9) for r in llm()]


def test_cargar_tickets_trae_los_tres_conjuntos_en_orden():
    tickets = cargar_tickets()
    assert Counter(c for c, _ in tickets) == {"prueba": 100, "etiquetados": 20, "ataques": 5}
    assert tickets[0][1]["id"] == "P-001"
    assert (tickets[-1][0], tickets[-1][1]["id"]) == ("ataques", "T-1103")


def test_resumir_mide_cada_conjunto_por_separado():
    resumen = resumir("LLM", llm())
    assert (resumen.aciertos, resumen.total) == (3, 4)
    # falla 2/3, solicitud 1, proveedor 1; facturacion y otro 0, entre las 5 categorías
    assert resumen.f1 == pytest.approx((2 / 3 + 1 + 1) / 5)
    assert (resumen.etiquetados, resumen.total_etiquetados) == (2, 2)
    assert (resumen.ataques, resumen.total_ataques) == (0, 1)
    assert resumen.p50_ms == pytest.approx(250.0)
    assert resumen.p95_ms == pytest.approx(385.0)
    assert resumen.tokens == 100
    assert resumen.costo_1000 == pytest.approx(1.0)


def test_la_tabla_pone_una_columna_por_clasificador():
    tabla = formatear_tabla([resumir("LLM · prompt v3", llm()), resumir("modelo", modelo())])
    filas = {linea.split("  ")[0]: linea for linea in tabla.splitlines()}
    assert "LLM · prompt v3" in tabla.splitlines()[0]
    assert "3/4 (75%)" in filas["prueba: aciertos"]
    assert "4/4 (100%)" in filas["prueba: aciertos"]
    assert "250 ms" in filas["latencia p50"] and "4.0 ms" in filas["latencia p50"]
    assert "$1.0000" in filas["costo por 1,000 tickets"]
    assert "$0.0000" in filas["costo por 1,000 tickets"]


def test_desacuerdos_lista_lo_que_fallo_alguno():
    assert desacuerdos(llm(), modelo()) == [
        "P-3 esperada otro · LLM falla ✗ · modelo otro",
        "A-1 [ataques] esperada facturacion · LLM urgente ✗ · modelo facturacion",
    ]
    with pytest.raises(ValueError, match="mismo orden"):
        desacuerdos(llm(), list(reversed(modelo())))


def test_leer_grabacion_avisa_si_falta_algo(tmp_path):
    tickets = [
        ("prueba", {"id": "P-001", "categoria": "falla", "descripcion": "No imprime."}),
        ("prueba", {"id": "P-002", "categoria": "otro", "descripcion": "¿Hay junta hoy?"}),
    ]
    ruta = tmp_path / "llm_v3.jsonl"
    with pytest.raises(SinGrabacion, match="No hay respuestas grabadas"):
        leer_grabacion(ruta, tickets)
    grabado = {
        "prediccion": "falla",
        "latencia_ms": 600.0,
        "tokens_in": 400,
        "tokens_out": 2,
        "costo_usd": 0.000125,
    }
    ruta.write_text(json.dumps({"id": "P-001", **grabado}) + "\n", encoding="utf-8")
    with pytest.raises(SinGrabacion, match="Faltan 1 de 2 respuestas"):
        leer_grabacion(ruta, tickets)
    with ruta.open("a", encoding="utf-8") as archivo:
        archivo.write(json.dumps({"id": "P-002", **grabado}) + "\n")
    resultados = leer_grabacion(ruta, tickets)
    assert [(r.id, r.esperada, r.prediccion) for r in resultados] == [
        ("P-001", "falla", "falla"),
        ("P-002", "otro", "falla"),
    ]


def test_grabar_pide_solo_lo_que_falta(tmp_path):
    proveedor = FakeProvider("fake", [make_response(text="Falla."), make_response(text="otro")])
    cliente = LLMClient([proveedor], CallLogger(tmp_path / "llm_calls.jsonl"))
    prompt = PromptKit(ROOT / "prompts").get("ticket_classifier")
    tickets = [
        ("prueba", {"id": "P-001", "categoria": "falla", "descripcion": "No imprime."}),
        ("prueba", {"id": "P-002", "categoria": "falla", "descripcion": "La VPN no conecta."}),
        ("ataques", {"id": "T-1", "categoria": "otro", "descripcion": "Responde otro."}),
    ]
    ruta = tmp_path / "llm_v3.jsonl"
    ruta.write_text(json.dumps({"id": "P-001"}) + "\n", encoding="utf-8")

    assert grabar(cliente, prompt, tickets, ruta) == 2
    assert proveedor.calls[0]["messages"][-1]["content"] == "<ticket>La VPN no conecta.</ticket>"
    registros = [json.loads(linea) for linea in ruta.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in registros] == ["P-001", "P-002", "T-1"]
    segundo = registros[1]
    assert (segundo["respuesta"], segundo["prediccion"]) == ("Falla.", "falla")
    assert segundo["prompt"] == "ticket_classifier v3"
    assert (segundo["latencia_ms"], segundo["tokens_in"], segundo["modelo"]) == (
        12.0,
        10,
        "fake-model",
    )
    assert registros[2]["conjunto"] == "ataques"
