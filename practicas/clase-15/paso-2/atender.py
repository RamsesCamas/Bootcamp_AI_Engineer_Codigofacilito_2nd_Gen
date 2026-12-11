"""Atiende un ticket y muestra qué decidió el agente y qué hizo.

Uso:
    uv run atender.py T01
    uv run atender.py T-1100 --sin-detector
    uv run atender.py T01 --llm real
"""

from __future__ import annotations

import argparse

from agente import Atencion, Config, Ticket, atender, buscar_ticket
from herramientas import Sistema
from llm import crear


def mostrar(ticket: Ticket, atencion: Atencion) -> None:
    print(f"Ticket {ticket.id}: {ticket.texto}")
    if atencion.decision is None:
        print(f"Revisión humana → {atencion.motivo}")
        return
    decision = atencion.decision
    print(f"Decisión: {decision.categoria}, prioridad {decision.prioridad}, ", end="")
    print(decision.accion.herramienta)
    for nombre, valor in decision.accion.argumentos.items():
        if nombre != "ticket":
            print(f"  {nombre}: {valor}")
    print(f"Efectos: {', '.join(atencion.efectos) or 'ninguno'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Atiende un ticket de datos/.")
    parser.add_argument("ticket")
    parser.add_argument("--prompt", choices=["v1", "v2"], default="v2")
    parser.add_argument("--llm", choices=["falso", "peor", "real"], default="falso")
    parser.add_argument("--sin-detector", action="store_true")
    args = parser.parse_args()
    ticket = buscar_ticket(args.ticket)
    config = Config(version=args.prompt, detector=not args.sin_detector)
    mostrar(ticket, atender(ticket, crear(args.llm), Sistema(), config))


if __name__ == "__main__":
    main()
