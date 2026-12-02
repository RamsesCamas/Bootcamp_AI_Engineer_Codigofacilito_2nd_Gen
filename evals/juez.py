"""LLM como juez: ¿la respuesta del agente dice los hechos del golden? (Clase 13)

El juez no pone una calificación del 1 al 10. Contesta sí o no por cada hecho, y si la
respuesta contradice alguno. El veredicto final, `correcta`, lo calcula el código y no el
LLM: así el criterio es el mismo en cada caso y se puede calibrar contra las etiquetas de
una persona (`evals/calibracion.py`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, Field, ValidationInfo, model_validator

from agents.react_agent import PROMPTS_DIR
from contracts.structured_output import generate_structured
from prompting import PromptKit

if TYPE_CHECKING:
    from core.llm_client import LLMClient


class Veredicto(BaseModel):
    hechos_cubiertos: list[bool]  # uno por hecho del caso, en el mismo orden
    contradice: bool  # la respuesta afirma algo contrario a un hecho
    razon: str = Field(max_length=400)

    @model_validator(mode="after")
    def _uno_por_hecho(self, info: ValidationInfo) -> Veredicto:
        n = (info.context or {}).get("hechos")
        if n is not None and len(self.hechos_cubiertos) != n:
            raise ValueError(f"hechos_cubiertos debe traer {n} valores, uno por hecho")
        return self

    @property
    def correcta(self) -> bool:
        """Dice todos los hechos y no contradice ninguno. Lo decide el código, no el LLM."""
        return all(self.hechos_cubiertos) and not self.contradice


def juzgar(client: LLMClient, pregunta: str, respuesta: str | None, hechos: list[str]) -> Veredicto:
    """El veredicto del juez sobre una respuesta, contra los hechos que debe decir."""
    if not respuesta:
        # Sin respuesta (se acabó el presupuesto o falló el proveedor) no hay nada que juzgar.
        return Veredicto(
            hechos_cubiertos=[False] * len(hechos), contradice=False, razon="Sin respuesta."
        )
    juez = PromptKit(PROMPTS_DIR).get("juez")
    return generate_structured(
        client,
        juez.render(
            pregunta=pregunta,
            respuesta=respuesta,
            hechos="\n".join(f"{i}. {hecho}" for i, hecho in enumerate(hechos, 1)),
        ),
        Veredicto,
        log_extra={"prompt_name": juez.name, "prompt_version": juez.version, "agent_kind": "juez"},
        validation_context={"hechos": len(hechos)},
        **juez.model_params,
    )
