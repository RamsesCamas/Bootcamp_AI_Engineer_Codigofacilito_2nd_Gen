"""Reto de la Clase 11: una persona aprueba las escrituras antes de que se ejecuten. Sin red."""

from __future__ import annotations

import json

import pytest

import main
import tools.tickets
from agents import ReActAgent
from agents.tools import ToolRunner
from contracts import BUSCAR_TICKET
from contracts.tool_schemas import CREAR_TICKET
from core.llm_client import LLMClient, ToolCall
from tests.agent_helpers import answer, reply, use_tool
from tests.conftest import FakeProvider

ARGS = {"asunto": "Falla en pagos", "descripcion": "Rechaza tarjetas", "prioridad": "alta"}


class Aprobador:
    """Un `aprobar` falso: contesta siempre lo mismo y anota qué le preguntaron."""

    def __init__(self, respuesta: bool) -> None:
        self.respuesta = respuesta
        self.preguntas: list[tuple[str, dict]] = []

    def __call__(self, nombre: str, argumentos: dict) -> bool:
        self.preguntas.append((nombre, argumentos))
        return self.respuesta


def crear(runner: ToolRunner) -> dict:
    message = runner.execute(ToolCall("c1", "crear_ticket", json.dumps(ARGS)))
    return json.loads(message["content"])


def tickets_creados() -> int:
    return len(tools.tickets._nuevos()["tickets"])


def test_si_rechaza_no_crea_nada():
    aprobar = Aprobador(False)

    resultado = crear(ToolRunner([CREAR_TICKET], aprobar=aprobar))

    assert resultado["error"]["tipo"] == "permiso"
    assert "rechazó" in resultado["error"]["mensaje"]
    assert aprobar.preguntas == [("crear_ticket", ARGS)]
    assert tickets_creados() == 0


def test_si_aprueba_lo_crea():
    resultado = crear(ToolRunner([CREAR_TICKET], aprobar=Aprobador(True)))

    assert resultado["duplicado_evitado"] is False
    assert tickets_creados() == 1


def test_la_lectura_nunca_pregunta():
    aprobar = Aprobador(False)
    runner = ToolRunner([BUSCAR_TICKET], aprobar=aprobar)

    message = runner.execute(ToolCall("c1", "buscar_ticket", '{"ticket_id": "T-1042"}'))

    assert "error" not in json.loads(message["content"])
    assert aprobar.preguntas == []


def test_el_log_registra_la_decision_sin_los_argumentos(tmp_path):
    log = tmp_path / "tool_calls.jsonl"
    crear(ToolRunner([CREAR_TICKET], aprobar=Aprobador(False), log_path=log))
    crear(ToolRunner([CREAR_TICKET], aprobar=Aprobador(True), log_path=log))

    texto = log.read_text(encoding="utf-8")
    eventos = [json.loads(linea) for linea in texto.splitlines()]
    assert [e["tool_aprobada"] for e in eventos] == [False, True]
    assert [e["tool_resultado"] for e in eventos] == ["permiso", "ok"]
    assert "Rechaza tarjetas" not in texto


def test_el_agente_recibe_el_rechazo(logger, fake_sleep):
    script = [use_tool("crear_ticket", **ARGS), answer("No lo creé: rechazaste la acción.")]
    provider = FakeProvider("gemini", [reply(paso) for paso in script])
    client = LLMClient([provider], logger, sleep=fake_sleep)
    runner = ToolRunner([CREAR_TICKET], aprobar=Aprobador(False))

    resultado = ReActAgent(client, [CREAR_TICKET], runner=runner).run("Crea un ticket de pagos")

    assert resultado.traza[0].observacion["error"]["tipo"] == "permiso"
    assert resultado.respuesta == "No lo creé: rechazaste la acción."
    assert tickets_creados() == 0


@pytest.mark.parametrize(
    ("tecleo", "esperado"), [("s", True), ("Sí", True), ("n", False), ("", False)]
)
def test_preguntar_en_terminal(monkeypatch, capsys, tecleo, esperado):
    monkeypatch.setattr("builtins.input", lambda _: tecleo)

    assert main.preguntar_en_terminal("crear_ticket", ARGS) is esperado
    assert "crear_ticket" in capsys.readouterr().out


def test_sin_terminal_nadie_aprueba(monkeypatch):
    def sin_terminal(_):
        raise EOFError

    monkeypatch.setattr("builtins.input", sin_terminal)

    assert main.preguntar_en_terminal("crear_ticket", ARGS) is False


def test_aprobar_requiere_agent(capsys):
    with pytest.raises(SystemExit):
        main.parse_args(["--aprobar", "Crea un ticket"])

    assert "--aprobar requiere --agent" in capsys.readouterr().err
