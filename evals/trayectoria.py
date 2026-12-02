"""La trayectoria: qué herramientas usó el agente y en qué orden (Clase 13).

Una respuesta puede salir bien con un camino equivocado: por ejemplo, contestar de memoria
sin buscar el ticket. La trayectoria se revisa con código, sin LLM: se compara la lista de
herramientas que usó el agente con la que espera el golden.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agents.trace import AgentResult


def herramientas(result: AgentResult) -> list[str]:
    """Las herramientas que usó el agente, en orden. Sirve igual para el ReAct y el equipo."""
    return [step.paso.herramienta for step in result.traza if step.paso.herramienta]


def en_orden(esperadas: list[str], usadas: list[str]) -> bool:
    """¿Aparecen las esperadas, en ese orden, dentro de las usadas? Puede haber pasos de más."""
    restantes = iter(usadas)
    return all(herramienta in restantes for herramienta in esperadas)


@dataclass(frozen=True)
class Trayectoria:
    exacta: bool  # las mismas herramientas, en el mismo orden
    ordenada: bool  # las esperadas en orden, aunque haya pasos de más
    precision: float  # de las llamadas que hizo, la fracción que esperábamos
    recall: float  # de las llamadas que esperábamos, la fracción que hizo


def comparar(esperadas: list[str], usadas: list[str]) -> Trayectoria:
    comunes = sum((Counter(esperadas) & Counter(usadas)).values())
    return Trayectoria(
        exacta=usadas == esperadas,
        ordenada=en_orden(esperadas, usadas),
        precision=comunes / len(usadas) if usadas else float(not esperadas),
        recall=comunes / len(esperadas) if esperadas else 1.0,
    )
