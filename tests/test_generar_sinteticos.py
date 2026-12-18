"""El generador de datos sintéticos (Clase 16), con un proveedor falso: sin red ni costo."""

from __future__ import annotations

import json
import random

import pytest

from core.llm_client import LLMClient
from core.logger import CallLogger
from prompting import CATEGORIES, PromptKit
from scripts.generar_sinteticos import (
    ROOT,
    SinProgreso,
    TicketGenerado,
    asignar_particiones,
    clave,
    claves_de_evaluacion,
    generar,
    limpiar,
)
from tests.conftest import FakeProvider, make_response

LOTE = [
    TicketGenerado(
        asunto="Impresora sin tóner",
        descripcion="La impresora del piso 2 se quedó sin tóner y no imprime.",
    ),
    TicketGenerado(
        asunto="Repetido", descripcion="¡La impresora del piso 2 se quedó SIN TÓNER y no imprime!"
    ),
    TicketGenerado(asunto="", descripcion="Sin asunto, aunque la descripción es larga."),
    TicketGenerado(asunto="Muy corto", descripcion="No sirve."),
    TicketGenerado(
        asunto="Trae la etiqueta",
        descripcion="Categoría: falla. El escáner no enciende desde ayer.",
    ),
    TicketGenerado(
        asunto="  Escáner   apagado ",
        descripcion="El escáner de recepción\nno enciende desde ayer.",
    ),
]


def respuesta(*descripciones: str) -> object:
    tickets = [{"asunto": f"Ticket {i}", "descripcion": d} for i, d in enumerate(descripciones)]
    return make_response(text=json.dumps({"tickets": tickets}, ensure_ascii=False))


def cliente(tmp_path, *respuestas) -> tuple[LLMClient, FakeProvider]:
    proveedor = FakeProvider("fake", list(respuestas))
    return LLMClient([proveedor], CallLogger(tmp_path / "llm_calls.jsonl")), proveedor


def ya_completos(por_categoria: int) -> list[dict]:
    """`por_categoria` tickets de cada categoría menos falla, que queda por generar."""
    tickets = []
    for categoria in CATEGORIES[1:]:
        for _ in range(por_categoria):
            n = len(tickets) + 1
            tickets.append(
                {"id": f"S-{n:04d}", "descripcion": f"ticket {n}", "categoria": categoria}
            )
    return tickets


@pytest.fixture
def prompt():
    return PromptKit(ROOT / "prompts").get("generador_tickets")


def test_clave_ignora_acentos_mayusculas_y_puntuacion():
    assert clave("¡Facturación DUPLICADA, otra vez!") == "facturacion duplicada otra vez"


def test_limpiar_descarta_invalidos_y_repetidos():
    vistos: set[str] = set()
    nuevos = limpiar(LOTE, "falla", vistos, limite=10)
    assert [t["asunto"] for t in nuevos] == ["Impresora sin tóner", "Escáner apagado"]
    assert nuevos[1]["descripcion"] == "El escáner de recepción no enciende desde ayer."
    assert {t["categoria"] for t in nuevos} == {"falla"}
    assert len(vistos) == 2


def test_limpiar_se_detiene_en_el_limite():
    vistos: set[str] = set()
    assert len(limpiar(LOTE, "falla", vistos, limite=1)) == 1
    assert len(vistos) == 1


def test_las_particiones_van_por_categoria_y_se_repiten():
    tickets = [{"id": f"S-{i:04d}", "categoria": CATEGORIES[i % 5]} for i in range(1, 51)]
    asignar_particiones(tickets, 0.2, semilla=16)
    for categoria in CATEGORIES:
        de_la_categoria = [t for t in tickets if t["categoria"] == categoria]
        assert sum(t["particion"] == "validacion" for t in de_la_categoria) == 2
    antes = {t["id"]: t["particion"] for t in tickets}
    random.Random(0).shuffle(tickets)
    asignar_particiones(tickets, 0.2, semilla=16)
    assert {t["id"]: t["particion"] for t in tickets} == antes


def test_los_tickets_de_evaluacion_quedan_fuera_del_entrenamiento():
    claves = claves_de_evaluacion()
    assert len(claves) == 125  # 100 de prueba, 20 etiquetados y 5 ataques
    p001 = "El aire acondicionado de la sala de servidores marca 31 °C desde la madrugada"
    assert clave(f"{p001} y las alarmas no dejan de sonar.") in claves


def test_el_prompt_del_generador_trae_las_reglas(prompt):
    sistema, usuario = (
        m["content"]
        for m in prompt.render(
            company="Acme Operaciones",
            n=25,
            categoria="falla",
            areas=["ventas", "almacén", "legal"],
            estilos=["breve", "formal", "con prisa"],
        )
    )
    for categoria in CATEGORIES:
        assert f"- {categoria}:" in sistema
    assert "Escribe 25 tickets de la categoría falla." in usuario
    assert "ventas, almacén, legal" in usuario
    assert "Que la quinta parte sean casos difíciles" in usuario


def test_generar_pide_hasta_completar_cada_categoria(tmp_path, prompt):
    respuestas = [
        respuesta(f"{c} uno, con texto suficiente.", f"{c} dos, otro texto.") for c in CATEGORIES
    ]
    llm, proveedor = cliente(tmp_path, *respuestas)
    tickets: list[dict] = []
    pedidos = generar(
        llm, prompt, tickets, set(), por_categoria=2, por_llamada=2, azar=random.Random(16)
    )
    assert pedidos == 5
    assert [t["id"] for t in tickets] == [f"S-{n:04d}" for n in range(1, 11)]
    assert [t["categoria"] for t in tickets] == [c for c in CATEGORIES for _ in range(2)]
    primer_usuario = proveedor.calls[0]["messages"][-1]["content"]
    assert "Escribe 2 tickets de la categoría falla." in primer_usuario


def test_generar_pide_otra_vez_lo_que_quito_por_repetido(tmp_path, prompt):
    llm, proveedor = cliente(
        tmp_path,
        respuesta("La VPN no conecta desde ayer.", "¡La VPN no conecta desde ayer!"),
        respuesta("El escáner de recepción no enciende."),
    )
    tickets = ya_completos(2)
    avances: list[str] = []
    pedidos = generar(
        llm,
        prompt,
        tickets,
        set(),
        por_categoria=2,
        por_llamada=2,
        azar=random.Random(16),
        al_avanzar=avances.append,
    )
    assert pedidos == 2
    assert [t["id"] for t in tickets[-2:]] == ["S-0009", "S-0010"]
    assert (
        "Escribe 1 ticket de la categoría falla." in proveedor.calls[1]["messages"][-1]["content"]
    )
    assert avances == ["falla", "falla"]


def test_generar_se_detiene_si_el_llm_solo_repite(tmp_path, prompt):
    repetido = "La impresora del piso 2 no imprime."
    llm, _ = cliente(tmp_path, *[respuesta(repetido) for _ in range(3)])
    with pytest.raises(SinProgreso, match="falla: 3 lotes seguidos"):
        generar(
            llm,
            prompt,
            ya_completos(2),
            {clave(repetido)},
            por_categoria=2,
            por_llamada=2,
            azar=random.Random(16),
        )
