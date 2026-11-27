"""Clase 12: un supervisor y dos especialistas en un grafo de LangGraph. Sin red."""

from __future__ import annotations

import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import ValidationError

import main
import tools.tickets
from agents.equipo import Decision, Equipo, dibujar_equipo, esperando
from agents.tools import ToolRunner
from contracts import BUSCAR_TICKET, CONSULTAR_PROVEEDOR
from contracts.tool_schemas import ACTUALIZAR_ESTADO, CREAR_TICKET
from core.errors import PermanentProviderError
from core.llm_client import LLMClient
from main import parse_args, run_agent
from tests.agent_helpers import answer, delegar, reply, responder, use_tool
from tests.conftest import FakeProvider

PREGUNTA = "¿Qué proveedor atiende el T-1043 y cuál es su contacto?"
HERRAMIENTAS = [BUSCAR_TICKET, CONSULTAR_PROVEEDOR, CREAR_TICKET]
CREAR = use_tool(
    "crear_ticket", asunto="Falla en pagos", descripcion="Rechaza tarjetas", prioridad="alta"
)


@pytest.fixture(autouse=True)
def _en_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # var/ queda en tmp_path
    monkeypatch.setattr(main, "TOOL_LOG_PATH", tmp_path / "tool_calls.jsonl")


def cliente(script, logger, fake_sleep):
    provider = FakeProvider("gemini", [reply(p) if isinstance(p, dict) else p for p in script])
    return provider, LLMClient([provider], logger, sleep=fake_sleep)


def equipo(script, logger, fake_sleep, herramientas=HERRAMIENTAS, **kwargs):
    provider, client = cliente(script, logger, fake_sleep)
    return provider, Equipo(client, herramientas, **kwargs)


def estado(grupo: Equipo, ejecucion: str = "e1") -> dict:
    return grupo.grafo.get_state({"configurable": {"thread_id": ejecucion}}).values


DOS_ESPECIALISTAS = [
    delegar("soporte", "Busca el T-1043 y dime qué proveedor lo atiende."),
    use_tool(ticket_id="T-1043"),
    answer("El T-1043 lo atiende PagosRed."),
    delegar("conocimiento", "Dame el contacto del proveedor PagosRed."),
    use_tool("consultar_proveedor", nombre="PagosRed"),
    answer("El contacto de PagosRed es soporte@pagosred.mx."),
    responder("Lo atiende PagosRed; su contacto es soporte@pagosred.mx."),
]


def test_delega_en_dos_especialistas_y_responde(logger, fake_sleep):
    eventos = []
    _, grupo = equipo(
        DOS_ESPECIALISTAS, logger, fake_sleep, on_event=lambda k, d: eventos.append(k)
    )

    resultado = grupo.run(PREGUNTA, ejecucion="e1")

    assert resultado.motivo == "respuesta"
    assert resultado.respuesta == "Lo atiende PagosRed; su contacto es soporte@pagosred.mx."
    assert resultado.llamadas == 7  # 3 del supervisor y 2 de cada especialista
    valores = estado(grupo)
    assert [p["agente"] for p in valores["pasos"]] == ["soporte", "conocimiento"]
    assert [i["agente"] for i in valores["informes"]] == ["soporte", "conocimiento"]
    assert eventos.count("decision") == 3 and eventos.count("informe") == 2


def test_cada_especialista_ve_su_encargo_y_no_el_de_otro(logger, fake_sleep):
    provider, grupo = equipo(DOS_ESPECIALISTAS, logger, fake_sleep)

    grupo.run(PREGUNTA, ejecucion="e1")

    # La llamada 5 es el primer paso de conocimiento.
    prompt = json.dumps(provider.calls[4]["messages"], ensure_ascii=False)
    assert "Dame el contacto del proveedor PagosRed." in prompt
    assert PREGUNTA in prompt
    assert "consultar_proveedor" in prompt
    assert "T-1043 lo atiende" not in prompt  # el informe de soporte no le llega
    assert "crear_ticket" not in prompt  # ni las herramientas de soporte


def test_el_supervisor_ve_los_informes(logger, fake_sleep):
    provider, grupo = equipo(DOS_ESPECIALISTAS, logger, fake_sleep)

    grupo.run(PREGUNTA, ejecucion="e1")

    ultimo = json.dumps(provider.calls[-1]["messages"], ensure_ascii=False)
    assert "El T-1043 lo atiende PagosRed." in ultimo
    assert "soporte@pagosred.mx" in ultimo


def test_un_especialista_no_usa_herramientas_ajenas(logger, fake_sleep):
    script = [
        delegar("conocimiento", "Crea un ticket de pagos."),
        CREAR,
        answer("No puedo crear tickets."),
        responder("Conocimiento no puede crear tickets."),
    ]
    _, grupo = equipo(script, logger, fake_sleep)

    grupo.run("Crea un ticket de pagos", ejecucion="e1")

    observacion = estado(grupo)["pasos"][0]["observacion"]
    assert observacion["error"]["tipo"] == "permiso"
    assert "conocimiento no tiene la herramienta crear_ticket" in observacion["error"]["mensaje"]
    assert len(tools.tickets._nuevos()["tickets"]) == 0


def test_sin_sus_herramientas_un_especialista_no_entra(logger, fake_sleep):
    _, grupo = equipo([], logger, fake_sleep, herramientas=[BUSCAR_TICKET])

    assert list(grupo.especialistas) == ["soporte"]
    assert [t.name for t in grupo.especialistas["soporte"]] == ["buscar_ticket"]


def test_la_decision_se_valida_contra_el_equipo():
    opciones = {"opciones": ["soporte", "responder"]}

    with pytest.raises(ValidationError, match="siguiente debe ser uno de"):
        Decision.model_validate(delegar("finanzas"), context=opciones)
    with pytest.raises(ValidationError, match="escribe la respuesta"):
        Decision.model_validate({**responder("x"), "respuesta": None}, context=opciones)
    with pytest.raises(ValidationError, match="escribe la instrucción"):
        Decision.model_validate({**delegar("soporte"), "instruccion": None}, context=opciones)


def test_con_cuatro_informes_solo_puede_responder(logger, fake_sleep):
    script = []
    for _ in range(4):
        script += [delegar("soporte", "Busca el T-1042."), answer("Está en revisión.")]
    # La quinta decisión quiere delegar otra vez: no es válida y se repara respondiendo.
    script += [delegar("soporte", "Búscalo otra vez."), responder("Está en revisión.")]
    _, grupo = equipo(script, logger, fake_sleep)

    resultado = grupo.run("¿Cómo va el T-1042?", ejecucion="e1")

    assert resultado.motivo == "respuesta"
    assert len(estado(grupo)["informes"]) == 4


def test_cli_con_agent_equipo(logger, fake_sleep, capsys):
    _, client = cliente(DOS_ESPECIALISTAS, logger, fake_sleep)

    codigo = run_agent(client, "equipo", PREGUNTA, verbose=True, ejecucion="e1")

    salida = capsys.readouterr().out
    assert codigo == 0
    assert "→ soporte: Busca el T-1043" in salida
    assert "← conocimiento: El contacto de PagosRed" in salida
    assert "[2] soporte · informe" in salida
    assert "checkpoints en var" in salida and "equipo.db" in salida


def test_flags_del_equipo():
    assert parse_args(["--agent", "equipo", "--sesion", "s1", "Hola"]).agent == "equipo"
    with pytest.raises(SystemExit):
        parse_args(["--agent", "equipo", "--verify", "Hola"])


def test_grafo_del_equipo_en_mermaid():
    salida = dibujar_equipo()
    assert "supervisor" in salida and "decidir" in salida and "actuar" in salida


# Aprobación humana con interrupt(): la ejecución se pausa y otro proceso la sigue.

PAUSA = [delegar("soporte", "Crea un ticket: el portal de pagos rechaza tarjetas."), CREAR]
DECIDE = {"quien": "ana", "cuando": "2026-11-27T19:05:00+00:00"}


def tickets_creados() -> int:
    return len(tools.tickets._nuevos()["tickets"])


def pausada(logger, fake_sleep) -> InMemorySaver:
    """Una ejecución que se detuvo antes de crear_ticket. El saver hace de var/equipo.db."""
    saver = InMemorySaver()
    _, primero = equipo(PAUSA, logger, fake_sleep, aprobacion=True, checkpointer=saver)
    assert primero.run("Crea un ticket de pagos", ejecucion="e1").motivo == "aprobacion"
    return saver


def test_antes_de_escribir_se_pausa(logger, fake_sleep):
    eventos = []
    _, grupo = equipo(
        PAUSA, logger, fake_sleep, aprobacion=True, on_event=lambda k, d: eventos.append((k, d))
    )

    resultado = grupo.run("Crea un ticket de pagos", ejecucion="e1")

    assert resultado.motivo == "aprobacion"
    assert tickets_creados() == 0
    foto = grupo.grafo.get_state({"configurable": {"thread_id": "e1"}})
    assert foto.next == ("actuar",)
    pausa = dict(eventos)["pausa"]
    assert (pausa["agente"], pausa["herramienta"]) == ("soporte", "crear_ticket")
    assert pausa["argumentos"]["prioridad"] == "alta"
    assert esperando(foto) == pausa


def test_otro_proceso_aprueba_y_sigue_sin_preguntarle_otra_vez_al_llm(logger, fake_sleep):
    saver = pausada(logger, fake_sleep)
    provider, segundo = equipo(
        [answer("Creé el T-2001."), responder("Listo: T-2001.")],
        logger,
        fake_sleep,
        checkpointer=saver,
        runner=ToolRunner(HERRAMIENTAS),
    )

    resultado = segundo.reanudar("e1", {"aprobada": True, **DECIDE})

    assert resultado.motivo == "respuesta"
    assert resultado.respuesta == "Listo: T-2001."
    assert len(provider.calls) == 2  # el informe y la respuesta: la acción ya estaba guardada
    assert tickets_creados() == 1
    paso = estado(segundo)["pasos"][0]
    assert paso["aprobacion"] == {"aprobada": True, **DECIDE}
    assert paso["observacion"]["duplicado_evitado"] is False


def test_otro_proceso_rechaza(logger, fake_sleep):
    saver = pausada(logger, fake_sleep)
    _, segundo = equipo(
        [answer("No lo creé: lo rechazaron."), responder("No se creó: lo rechazaste.")],
        logger,
        fake_sleep,
        checkpointer=saver,
    )

    resultado = segundo.reanudar("e1", {"aprobada": False, **DECIDE})

    assert resultado.respuesta == "No se creó: lo rechazaste."
    assert tickets_creados() == 0
    paso = estado(segundo)["pasos"][0]
    assert paso["observacion"]["error"]["tipo"] == "permiso"
    assert paso["aprobacion"]["aprobada"] is False


def test_la_politica_de_aprobacion_viaja_en_el_estado(logger, fake_sleep):
    saver = pausada(logger, fake_sleep)
    # El segundo proceso se crea sin aprobacion=True: la siguiente escritura igual se pausa.
    otra = use_tool("actualizar_estado", ticket_id="T-1042", estado="resuelto")
    _, segundo = equipo(
        [otra],
        logger,
        fake_sleep,
        herramientas=[*HERRAMIENTAS, ACTUALIZAR_ESTADO],
        checkpointer=saver,
        runner=ToolRunner([*HERRAMIENTAS, ACTUALIZAR_ESTADO]),
    )

    resultado = segundo.reanudar("e1", {"aprobada": True, **DECIDE})

    assert resultado.motivo == "aprobacion"
    assert tickets_creados() == 1
    foto = segundo.grafo.get_state({"configurable": {"thread_id": "e1"}})
    assert esperando(foto)["herramienta"] == "actualizar_estado"


def test_la_decision_solo_va_con_una_pausa(logger, fake_sleep):
    saver = pausada(logger, fake_sleep)
    _, segundo = equipo([], logger, fake_sleep, checkpointer=saver)
    with pytest.raises(ValueError, match="espera que apruebes crear_ticket"):
        segundo.reanudar("e1")

    caida = PermanentProviderError("gemini", "sin cuota")
    _, grupo = equipo([delegar("soporte"), caida], logger, fake_sleep, checkpointer=saver)
    assert grupo.run("¿Cómo va el T-1042?", ejecucion="e2").motivo == "error"
    with pytest.raises(ValueError, match="no espera ninguna aprobación"):
        grupo.reanudar("e2", {"aprobada": True, **DECIDE})


def test_cli_pausa_y_otra_terminal_aprueba(logger, fake_sleep, capsys):
    _, client = cliente(PAUSA, logger, fake_sleep)

    codigo = run_agent(
        client, "equipo", "Crea un ticket de pagos", False, ejecucion="e1", aprobar=True
    )

    salida = capsys.readouterr()
    assert codigo == 3
    assert "pausa: soporte quiere crear_ticket" in salida.out
    assert "Aprueba con: uv run main.py --agent equipo --reanudar e1 --decision si" in salida.err
    assert tickets_creados() == 0

    _, client = cliente(
        [answer("Creé el T-2001."), responder("Listo: T-2001.")], logger, fake_sleep
    )
    codigo = run_agent(client, "equipo", None, False, reanudar="e1", decision="si")

    assert codigo == 0
    assert "Listo: T-2001." in capsys.readouterr().out
    assert tickets_creados() == 1


def test_flags_de_aprobacion():
    args = parse_args(["--agent", "equipo", "--reanudar", "e1", "--decision", "si"])
    assert args.decision == "si"
    with pytest.raises(SystemExit):
        parse_args(["--agent", "grafo", "--reanudar", "e1", "--decision", "si"])
    with pytest.raises(SystemExit):
        parse_args(["--agent", "equipo", "--decision", "no", "Hola"])
