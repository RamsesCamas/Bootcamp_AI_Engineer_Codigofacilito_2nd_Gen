"""Un equipo de agentes con LangGraph: un supervisor y dos especialistas (Clase 12).

El supervisor no usa herramientas. Lee la pregunta y los informes, y decide quién trabaja y
con qué instrucción, o responde. Cada especialista corre el ciclo de la Clase 11 con sus
propias herramientas, y solo ve la pregunta, su instrucción y sus propios pasos:

    START → supervisor ─┬→ decidir ─┬→ actuar → decidir
                        │           └→ supervisor (el especialista entrega su informe)
                        └→ END (respondió o se acabó el presupuesto)

Cada salto entre agentes es un handoff: el nodo regresa un `Command` que actualiza el estado
y dice qué nodo sigue. El estado es el pizarrón compartido: ahí quedan los informes y los
pasos de todos, cada paso con el nombre del especialista que lo dio.

Solo `soporte` escribe y, con `aprobacion=True`, cada escritura espera a una persona:
`actuar` se detiene con `interrupt()` y la ejecución queda en el checkpointer, sin ningún
proceso esperando. Otro proceso, en otra terminal o al día siguiente, la sigue con la
decisión: `reanudar(id, decision)` invoca el grafo con `Command(resume=decision)`.
"""

from __future__ import annotations

import json
import operator
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field, ValidationInfo, model_validator

from agents.budget import AgentBudget
from agents.checkpoint import dict_a_paso
from agents.react_agent import (
    COMPANY,
    PROMPTS_DIR,
    AgentStep,
    EventHandler,
    describe_tools,
    format_trace,
)
from agents.tools import POLITICAS, SIN_POLITICA, rechazo
from agents.trace import AgentResult
from contracts.structured_output import StructuredOutputError, generate_structured
from contracts.tool_loop import execute_tool
from contracts.tool_schemas import tool_error
from core.errors import AllProvidersFailedError
from prompting import PromptKit

if TYPE_CHECKING:
    from langgraph.checkpoint.base import BaseCheckpointSaver
    from langgraph.types import StateSnapshot

    from agents.tools import ToolRunner
    from contracts.tool_schemas import ToolSpec
    from core.llm_client import LLMClient, ToolCall

EQUIPO_PATH = Path("var") / "equipo.db"  # los checkpoints del equipo, aparte de los del grafo
MAX_DELEGACIONES = 4  # con 4 informes, el supervisor ya solo puede responder


@dataclass(frozen=True)
class Especialista:
    """Lo único que el supervisor sabe de un especialista, y las herramientas que puede usar."""

    descripcion: str
    herramientas: frozenset[str]


EQUIPO: dict[str, Especialista] = {
    "soporte": Especialista(
        "tickets: busca uno por su ID (estado, historial y el proveedor que lo atiende), "
        "lista los de un proveedor, cambia su estado y crea tickets nuevos. Es el único que "
        "ve los tickets y el único que escribe.",
        frozenset(
            {"buscar_ticket", "listar_tickets_por_proveedor", "actualizar_estado", "crear_ticket"}
        ),
    ),
    "conocimiento": Especialista(
        "solo lectura y no busca tickets: la ficha de un proveedor a partir de su nombre "
        "(servicio, SLA y contacto), políticas, runbooks y contratos, el grafo de relaciones "
        "y lo que el usuario contó en otras sesiones.",
        frozenset(
            {"consultar_proveedor", "buscar_documentos", "consultar_grafo", "consultar_memoria"}
        ),
    ),
}


class EstadoEquipo(TypedDict):
    pregunta: str
    historial: str
    request_id: str
    agente: str | None  # el especialista que trabaja; None cuando le toca al supervisor
    instruccion: str | None  # lo que el supervisor le encargó
    pasos: Annotated[list[dict], operator.add]  # de todos los especialistas, con su nombre
    pendiente: dict | None
    informes: Annotated[list[dict], operator.add]  # lo que entregó cada especialista
    respuesta: str | None
    motivo: str | None
    aprobacion: bool  # la política viaja con la ejecución: sigue igual al reanudar


class Decision(BaseModel):
    """Lo que decide el supervisor en cada turno: delegar o responder."""

    pensamiento: str = Field(max_length=400)
    siguiente: str  # el nombre de un especialista o "responder"
    instruccion: str | None = Field(default=None, max_length=800)
    respuesta: str | None = None

    @model_validator(mode="after")
    def _completa(self, info: ValidationInfo) -> Decision:
        opciones = (info.context or {}).get("opciones")
        if opciones and self.siguiente not in opciones:
            raise ValueError(f"siguiente debe ser uno de {opciones}")
        if self.siguiente == "responder" and not self.respuesta:
            raise ValueError('con siguiente = "responder", escribe la respuesta')
        if self.siguiente != "responder" and not self.instruccion:
            raise ValueError("para delegar, escribe la instrucción")
        return self


def formatear_informes(informes: list[dict]) -> str:
    """Los informes para el prompt del supervisor, del primero al último."""
    return "\n".join(
        f"{i}. {informe['agente']} ({informe['instruccion']}): {informe['resultado']}"
        for i, informe in enumerate(informes, start=1)
    )


class Equipo:
    """Un supervisor y sus especialistas en un solo grafo, con checkpoints."""

    def __init__(
        self,
        client: LLMClient,
        tools: list[ToolSpec],
        *,
        equipo: dict[str, Especialista] = EQUIPO,
        budget: AgentBudget | None = None,
        runner: ToolRunner | None = None,
        checkpointer: BaseCheckpointSaver | None = None,
        clock: Callable[[], float] = time.monotonic,
        on_event: EventHandler | None = None,
        aprobacion: bool = False,
    ) -> None:
        self.client = client
        self.aprobacion = aprobacion  # con True, cada escritura espera a una persona
        # Cada especialista recibe solo sus herramientas; si no tiene ninguna, no entra.
        repartidas = {
            nombre: [tool for tool in tools if tool.name in especialista.herramientas]
            for nombre, especialista in equipo.items()
        }
        self.especialistas = {nombre: propias for nombre, propias in repartidas.items() if propias}
        self.descripciones = {nombre: equipo[nombre].descripcion for nombre in self.especialistas}
        # El equipo hace más llamadas que un agente solo: más pasos y más tiempo.
        self.budget = budget or AgentBudget(max_pasos=8, max_segundos=120)
        self.runner = runner
        self.clock = clock
        self.on_event = on_event
        self.prompt = PromptKit(PROMPTS_DIR).get("supervisor")
        self.prompt_especialista = PromptKit(PROMPTS_DIR).get("react_agent")
        self.grafo = self._construir().compile(checkpointer=checkpointer or InMemorySaver())
        self.ejecucion = ""
        self._inicio = 0.0

    def _construir(self) -> StateGraph:
        grafo = StateGraph(EstadoEquipo)
        grafo.add_node("supervisor", self._supervisor)
        grafo.add_node("decidir", self._decidir)
        grafo.add_node("actuar", self._actuar)
        grafo.add_edge(START, "supervisor")
        grafo.add_edge("actuar", "decidir")
        # supervisor y decidir no tienen aristas: regresan un Command con el siguiente nodo.
        return grafo

    def _emit(self, kind: str, **data: Any) -> None:
        if self.on_event:
            self.on_event(kind, data)

    def _presupuesto(self, estado: EstadoEquipo) -> str | None:
        """El presupuesto cuenta los pasos con herramienta de todo el equipo."""
        pasos = estado["pasos"]
        return self.budget.exhausted_totals(
            len(pasos),
            sum(p["tokens"] for p in pasos),
            sum(p["cost_usd"] for p in pasos),
            self.clock() - self._inicio,
        )

    def _supervisor(self, estado: EstadoEquipo) -> Command[Literal["decidir", "__end__"]]:
        """Delega en un especialista, con una instrucción, o responde con los informes."""
        motivo = self._presupuesto(estado)
        if motivo:
            return Command(goto=END, update={"motivo": motivo})
        opciones = [*self.especialistas, "responder"]
        if len(estado["informes"]) >= MAX_DELEGACIONES:
            opciones = ["responder"]
        mensajes = self.prompt.render(
            company=COMPANY,
            especialistas="\n".join(f"- {n}: {d}" for n, d in self.descripciones.items()),
            historial=estado["historial"],
            pregunta=estado["pregunta"],
            informes=formatear_informes(estado["informes"]),
        )
        log_extra = {
            "prompt_name": self.prompt.name,
            "prompt_version": self.prompt.version,
            "agent_kind": "equipo:supervisor",
            "agent_run_id": self.ejecucion,
            "agent_step": len(estado["informes"]) + 1,
        }
        decision = generate_structured(
            self.client,
            mensajes,
            Decision,
            log_extra=log_extra,
            validation_context={"opciones": opciones},
            **self.prompt.model_params,
        )
        self._emit("decision", decision=decision)
        if decision.siguiente == "responder":
            return Command(
                goto=END, update={"respuesta": decision.respuesta, "motivo": "respuesta"}
            )
        # Handoff: el supervisor le pasa el control y el encargo al especialista.
        encargo = {"agente": decision.siguiente, "instruccion": decision.instruccion}
        return Command(goto="decidir", update=encargo)

    def _decidir(self, estado: EstadoEquipo) -> Command[Literal["actuar", "supervisor", "__end__"]]:
        """El especialista da un paso: usa una de sus herramientas o entrega su informe."""
        motivo = self._presupuesto(estado)
        if motivo:
            return Command(goto=END, update={"motivo": motivo})
        agente = estado["agente"]
        encargo = len(estado["informes"])  # cuántos encargos terminaron antes de este
        propios = [p for p in estado["pasos"] if p["encargo"] == encargo]
        n = len(estado["pasos"]) + 1
        mensajes = self.prompt_especialista.render(
            company=COMPANY,
            tools=describe_tools(self.especialistas[agente]),
            # Lo que ve el especialista: su instrucción y la pregunta, no los otros informes.
            # La última línea evita que tome la instrucción («entrega su estado…») por datos.
            pregunta=(
                f"{estado['instruccion']}\n(Pregunta del usuario: {estado['pregunta']})\n"
                "Los datos de tickets y proveedores que ya existen salen de tus herramientas."
            ),
            traza=format_trace([dict_a_paso(p) for p in propios]),
            historial="",
        )
        log_extra = {
            "prompt_name": self.prompt_especialista.name,
            "prompt_version": self.prompt_especialista.version,
            "agent_kind": f"equipo:{agente}",
            "agent_run_id": self.ejecucion,
            "agent_step": n,
        }
        with self.client.track() as uso:
            paso = generate_structured(
                self.client,
                mensajes,
                AgentStep,
                log_extra=log_extra,
                **self.prompt_especialista.model_params,
            )
        self._emit("paso", n=n, paso=paso, agente=agente)
        if paso.accion == "responder":
            informe = {
                "agente": agente,
                "instruccion": estado["instruccion"],
                "resultado": paso.respuesta,
            }
            self._emit("informe", **informe)
            # Handoff de regreso: el informe va al pizarrón y el control, al supervisor.
            update = {"informes": [informe], "agente": None, "instruccion": None}
            return Command(goto="supervisor", update=update)
        pendiente = {
            "paso": paso.model_dump(),
            "tokens": uso.tokens,
            "cost_usd": uso.cost_usd,
            "latency_ms": uso.latency_ms,
            "agente": agente,
            "encargo": encargo,
        }
        return Command(goto="actuar", update={"pendiente": pendiente})

    def _actuar(self, estado: EstadoEquipo) -> dict:
        """Ejecuta la herramienta del especialista. Antes de una escritura, pide aprobación."""
        pendiente = estado["pendiente"]
        agente = pendiente["agente"]
        n = len(estado["pasos"]) + 1
        call = AgentStep.model_validate(pendiente["paso"]).as_tool_call(f"paso-{n}")
        propias = {tool.name: tool for tool in self.especialistas[agente]}
        aprobacion = None
        if call.name not in propias:
            observacion = tool_error(
                "permiso",
                f"{agente} no tiene la herramienta {call.name}",
                sugerencia=f"Usa una de las tuyas: {', '.join(sorted(propias))}.",
            )
        elif estado["aprobacion"] and self._escribe(call.name):
            pregunta = {
                "agente": agente,
                "herramienta": call.name,
                "argumentos": json.loads(call.arguments),
            }
            # Aquí se pausa la ejecución. Al reanudar, el nodo vuelve a correr desde arriba
            # e interrupt() regresa la decisión: por eso no hay efectos antes de esta línea.
            aprobacion = interrupt(pregunta)
            if aprobacion["aprobada"]:
                observacion = self._ejecutar(call, estado["request_id"], propias)
            else:
                observacion = rechazo(call.name)  # el mismo error que el reto de la Clase 11
        else:
            observacion = self._ejecutar(call, estado["request_id"], propias)
        self._emit("observacion", n=n, observacion=observacion)
        # Auditoría: el paso guarda quién lo dio y, si hubo, qué decidió la persona y cuándo.
        paso = {**pendiente, "observacion": observacion, "aprobacion": aprobacion}
        return {"pasos": [paso], "pendiente": None}

    def _escribe(self, nombre: str) -> bool:
        politica = self.runner.politica(nombre) if self.runner else POLITICAS.get(nombre)
        return (politica or SIN_POLITICA).permiso == "escritura"

    def _ejecutar(self, call: ToolCall, request_id: str, propias: dict[str, ToolSpec]) -> dict:
        if self.runner:
            self.runner.request_id = request_id  # el mismo al reanudar (Clase 11)
            message = self.runner.execute(call)
        else:
            message = execute_tool(call, propias)
        return json.loads(message["content"])

    def _config(self) -> dict:
        return {"configurable": {"thread_id": self.ejecucion}}

    def run(
        self, pregunta: str, historial: str = "", *, ejecucion: str | None = None
    ) -> AgentResult:
        """Una ejecución nueva del equipo. `ejecucion` es su thread_id en el checkpointer."""
        self.ejecucion = ejecucion or uuid.uuid4().hex[:8]
        if self.grafo.get_state(self._config()).values:
            raise ValueError(
                f"ya existe la ejecución {self.ejecucion}; usa --reanudar {self.ejecucion} o "
                "elige otro id."
            )
        entrada = {
            "pregunta": pregunta,
            "historial": historial,
            "request_id": uuid.uuid4().hex,
            "agente": None,
            "instruccion": None,
            "pasos": [],
            "pendiente": None,
            "informes": [],
            "respuesta": None,
            "motivo": None,
            "aprobacion": self.aprobacion,
        }
        return self._invocar(entrada)

    def reanudar(self, ejecucion: str, decision: dict | None = None) -> AgentResult:
        """Sigue desde el último checkpoint. Si espera una aprobación, con la `decision`."""
        self.ejecucion = ejecucion
        foto = self.grafo.get_state(self._config())
        if not foto.values:
            raise LookupError(f"no hay una ejecución {ejecucion} en el checkpointer.")
        if not foto.next:
            raise ValueError(f"la ejecución {ejecucion} ya terminó ({foto.values['motivo']}).")
        espera = esperando(foto)
        if espera and decision is None:
            raise ValueError(
                f"la ejecución {ejecucion} espera que apruebes {espera['herramienta']}: "
                "usa --decision si o --decision no."
            )
        if decision is not None and not espera:
            raise ValueError(f"la ejecución {ejecucion} no espera ninguna aprobación.")
        self._emit("reanudada", pasos=len(foto.values["pasos"]))
        return self._invocar(Command(resume=decision) if decision else None)

    def _invocar(self, entrada: dict | Command | None) -> AgentResult:
        self._inicio = self.clock()
        with self.client.track() as total:
            try:
                self.grafo.invoke(entrada, self._config(), durability="sync")
            except (StructuredOutputError, AllProvidersFailedError):
                pass  # el último checkpoint queda guardado: se puede reanudar
        foto = self.grafo.get_state(self._config())
        valores = foto.values
        espera = esperando(foto)
        if espera:
            self._emit("pausa", **espera)
        result = AgentResult(
            respuesta=valores["respuesta"],
            traza=[dict_a_paso(p) for p in valores["pasos"]],
            motivo=valores["motivo"] or ("aprobacion" if espera else "error"),
            llamadas=total.calls,
            tokens=total.tokens,
            cost_usd=total.cost_usd,
            latency_ms=total.latency_ms,
        )
        if total.calls and self.client.last_request_id:
            self.client.logger.annotate(self.client.last_request_id, stop_reason=result.motivo)
        self._emit("fin", resultado=result)
        return result


def esperando(foto: StateSnapshot) -> dict | None:
    """Lo que espera aprobación en una ejecución en pausa (lo que se pasó a interrupt())."""
    for tarea in foto.tasks:
        for pausa in tarea.interrupts:
            return pausa.value
    return None


def dibujar_equipo() -> str:
    """El grafo del equipo en Mermaid, sin llamar al LLM (se puede pegar en mermaid.live)."""
    return Equipo(None, []).grafo.get_graph().draw_mermaid()
