"""Clase 11: scripts/ejecuciones.py lee los checkpoints sin llamar al LLM. Sin red."""

from __future__ import annotations

from langgraph.checkpoint.memory import InMemorySaver

from agents.equipo import Equipo
from agents.grafo_react import AgenteGrafo, abrir_checkpointer
from agents.tools import ToolRunner
from contracts import BUSCAR_TICKET
from contracts.tool_schemas import CREAR_TICKET
from core.llm_client import LLMClient
from scripts.ejecuciones import auditoria
from scripts.ejecuciones import main as ejecuciones_main
from tests.agent_helpers import answer, delegar, reply, responder, use_tool
from tests.conftest import FakeProvider


def una_ejecucion(db, logger, fake_sleep) -> None:
    """Dos herramientas y la respuesta: tres veces decidir y dos veces actuar."""
    script = [use_tool(), use_tool(ticket_id="T-1043"), answer("El T-1043 va más atrasado.")]
    provider = FakeProvider("gemini", [reply(paso) for paso in script])
    client = LLMClient([provider], logger, sleep=fake_sleep)
    with abrir_checkpointer(db) as saver:
        grafo = AgenteGrafo(client, [BUSCAR_TICKET], checkpointer=saver)
        grafo.run("Compara el T-1042 y el T-1043", ejecucion="e1")


def test_historial(tmp_path, logger, fake_sleep, capsys):
    db = tmp_path / "checkpoints.db"
    una_ejecucion(db, logger, fake_sleep)

    assert ejecuciones_main(["--db", str(db), "historial", "e1"]) == 0

    renglones = capsys.readouterr().out.splitlines()[1:]  # sin el encabezado
    corrio = [renglon.split()[2] for renglon in renglones]
    assert corrio.count("decidir") == 3 and corrio.count("actuar") == 2
    assert renglones[-1].split()[-2:] == ["FIN", "2"]


def test_listar(tmp_path, logger, fake_sleep, capsys):
    db = tmp_path / "checkpoints.db"
    una_ejecucion(db, logger, fake_sleep)

    assert ejecuciones_main(["--db", str(db), "listar"]) == 0
    assert capsys.readouterr().out.strip() == "e1  2 pasos · terminó: respuesta"


def test_sin_checkpoints_o_sin_esa_ejecucion(tmp_path, logger, fake_sleep, capsys):
    db = tmp_path / "checkpoints.db"
    assert ejecuciones_main(["--db", str(db), "listar"]) == 1

    una_ejecucion(db, logger, fake_sleep)
    assert ejecuciones_main(["--db", str(db), "historial", "otra"]) == 1
    assert "no hay una ejecución otra" in capsys.readouterr().err


def test_grafo_en_mermaid(capsys):
    assert ejecuciones_main(["grafo"]) == 0
    salida = capsys.readouterr().out
    assert "decidir" in salida and "actuar" in salida


def test_el_equipo_en_pausa_y_su_grafo(tmp_path, logger, fake_sleep, capsys):
    db = tmp_path / "equipo.db"
    crear = use_tool(
        "crear_ticket", asunto="Falla en pagos", descripcion="Rechaza tarjetas", prioridad="alta"
    )
    provider = FakeProvider("gemini", [reply(delegar("soporte", "Crea el ticket.")), reply(crear)])
    client = LLMClient([provider], logger, sleep=fake_sleep)
    with abrir_checkpointer(db) as saver:
        grupo = Equipo(client, [CREAR_TICKET], checkpointer=saver, aprobacion=True)
        grupo.run("Crea un ticket de pagos", ejecucion="e1")

    assert ejecuciones_main(["--equipo", "--db", str(db), "listar"]) == 0
    assert capsys.readouterr().out.strip() == "e1  0 pasos · espera aprobación: crear_ticket"
    assert ejecuciones_main(["--equipo", "grafo"]) == 0
    assert "supervisor" in capsys.readouterr().out


# Práctica guiada de la Clase 12: la auditoría de una ejecución del equipo.

CREAR = use_tool(
    "crear_ticket", asunto="Falla en pagos", descripcion="Rechaza tarjetas", prioridad="alta"
)
DECIDE = {"quien": "ana", "cuando": "2026-11-27T19:05:00+00:00"}


def equipo(script, logger, fake_sleep, saver, **kwargs) -> Equipo:
    provider = FakeProvider("gemini", [reply(paso) for paso in script])
    client = LLMClient([provider], logger, sleep=fake_sleep)
    return Equipo(client, [CREAR_TICKET], checkpointer=saver, **kwargs)


def en_pausa(logger, fake_sleep, saver) -> None:
    script = [delegar("soporte", "Crea el ticket."), CREAR]
    grupo = equipo(script, logger, fake_sleep, saver, aprobacion=True)
    grupo.run("Crea un ticket de pagos", ejecucion="e1")


def decidida(aprobada: bool, logger, fake_sleep) -> Equipo:
    saver = InMemorySaver()
    en_pausa(logger, fake_sleep, saver)
    script = [answer("Listo."), responder("Listo.")]
    grupo = equipo(script, logger, fake_sleep, saver, runner=ToolRunner([CREAR_TICKET]))
    grupo.reanudar("e1", {"aprobada": aprobada, **DECIDE})
    return grupo


def test_auditoria_de_una_escritura_aprobada(logger, fake_sleep):
    renglones = auditoria(decidida(True, logger, fake_sleep), "e1")

    assert len(renglones) == 2  # el encabezado y el paso
    assert renglones[1].split()[:4] == ["1", "soporte", "crear_ticket", "ok"]
    assert renglones[1].endswith("aprobó ana · 2026-11-27T19:05:00+00:00")


def test_auditoria_de_una_escritura_rechazada(logger, fake_sleep):
    renglones = auditoria(decidida(False, logger, fake_sleep), "e1")

    assert renglones[1].split()[:4] == ["1", "soporte", "crear_ticket", "permiso"]
    assert "rechazó ana" in renglones[1]


def test_auditoria_de_una_ejecucion_en_pausa(tmp_path, logger, fake_sleep, capsys):
    db = tmp_path / "equipo.db"
    with abrir_checkpointer(db) as saver:
        en_pausa(logger, fake_sleep, saver)

    assert ejecuciones_main(["--equipo", "--db", str(db), "auditoria", "e1"]) == 0
    assert capsys.readouterr().out.splitlines()[-1].split() == [
        "1",
        "soporte",
        "crear_ticket",
        "-",
        "espera",
    ]
    assert ejecuciones_main(["--equipo", "--db", str(db), "auditoria", "e9"]) == 1
