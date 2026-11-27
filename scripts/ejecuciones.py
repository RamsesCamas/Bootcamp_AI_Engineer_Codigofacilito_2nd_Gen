"""Las ejecuciones del agente como grafo y del equipo, desde la terminal (Clases 11 y 12).

    uv run scripts/ejecuciones.py listar
    uv run scripts/ejecuciones.py historial demo
    uv run scripts/ejecuciones.py grafo
    uv run scripts/ejecuciones.py --equipo listar
    uv run scripts/ejecuciones.py --equipo auditoria e1

Los checkpoints del grafo viven en var/checkpoints.db; con --equipo, los del equipo, en
var/equipo.db. `listar` muestra cada ejecución con sus pasos y si terminó o espera una
aprobación; `historial` recorre sus checkpoints del más viejo al más nuevo, con el nodo que
corrió en cada uno; `grafo` imprime el grafo en Mermaid; `auditoria`, quién dio cada paso de
una ejecución del equipo y quién aprobó cada escritura. Ninguno llama al LLM.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # Para importar los paquetes del repo al correr como script.

from agents.equipo import EQUIPO_PATH, Equipo, dibujar_equipo, esperando  # noqa: E402
from agents.grafo_react import (  # noqa: E402
    CHECKPOINTS_PATH,
    AgenteGrafo,
    abrir_checkpointer,
    dibujar,
)

if TYPE_CHECKING:
    from langgraph.checkpoint.sqlite import SqliteSaver


def config(ejecucion: str) -> dict:
    return {"configurable": {"thread_id": ejecucion}}


def resumen(valores: dict, siguiente: tuple[str, ...], espera: dict | None = None) -> str:
    pasos = len(valores.get("pasos", []))
    if espera:  # Clase 12: en pausa con interrupt()
        return f"{pasos} pasos · espera aprobación: {espera['herramienta']}"
    if siguiente:
        return f"{pasos} pasos · pendiente: {', '.join(siguiente)}"
    return f"{pasos} pasos · terminó: {valores.get('motivo')}"


def listar(agente: AgenteGrafo | Equipo, saver: SqliteSaver) -> list[str]:
    """Una línea por ejecución. `saver.list(None)` regresa los checkpoints de todos los hilos."""
    ids = dict.fromkeys(t.config["configurable"]["thread_id"] for t in saver.list(None))
    lineas = []
    for ejecucion in ids:
        foto = agente.grafo.get_state(config(ejecucion))
        lineas.append(f"{ejecucion}  {resumen(foto.values, foto.next, esperando(foto))}")
    return lineas


def historial(agente: AgenteGrafo | Equipo, ejecucion: str) -> list[str]:
    """Un renglón por checkpoint. El nodo que corrió es el `next` del checkpoint anterior."""
    fotos = list(agente.grafo.get_state_history(config(ejecucion)))
    if not fotos:
        return []
    lineas = [f"{'paso':>4}  {'fuente':<6}  {'corrió':<10} {'sigue':<10} pasos"]
    anterior: tuple[str, ...] = ()
    for foto in reversed(fotos):  # LangGraph los da del más nuevo al más viejo
        corrio = ", ".join(anterior) or "-"
        sigue = ", ".join(foto.next) or "FIN"
        pasos = len(foto.values.get("pasos", []))
        paso, fuente = foto.metadata["step"], foto.metadata["source"]
        lineas.append(f"{paso:>4}  {fuente:<6}  {corrio:<10} {sigue:<10} {pasos}")
        anterior = foto.next
    return lineas


def resultado(observacion: dict) -> str:
    """La columna resultado: "ok", el tipo de un tool_error o "error" si vino en texto."""
    error = observacion.get("error")
    if isinstance(error, dict):
        return error["tipo"]
    return "error" if error else "ok"


def decision(aprobacion: dict | None) -> str:
    if aprobacion is None:
        return "-"  # lectura, o escritura sin --aprobar
    verbo = "aprobó" if aprobacion["aprobada"] else "rechazó"
    return f"{verbo} {aprobacion['quien']} · {aprobacion['cuando']}"


def auditoria(agente: Equipo, ejecucion: str) -> list[str]:
    """Quién dio cada paso de una ejecución del equipo y quién aprobó cada escritura."""
    foto = agente.grafo.get_state(config(ejecucion))
    if not foto.values:
        return []
    lineas = [f"{'paso':>4}  {'agente':<12} {'herramienta':<28} {'resultado':<9}  aprobación"]
    pasos = foto.values["pasos"]
    for n, paso in enumerate(pasos, start=1):
        herramienta = paso["paso"]["herramienta"]
        lineas.append(
            f"{n:>4}  {paso['agente']:<12} {herramienta:<28} {resultado(paso['observacion']):<9}  "
            f"{decision(paso['aprobacion'])}"
        )
    espera = esperando(foto)
    if espera:  # en pausa: el paso que espera todavía no está en `pasos`
        n = len(pasos) + 1
        lineas.append(
            f"{n:>4}  {espera['agente']:<12} {espera['herramienta']:<28} {'-':<9}  espera"
        )
    return lineas


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ejecuciones del grafo y del equipo.")
    parser.add_argument(
        "--equipo", action="store_true", help="Las ejecuciones del equipo (Clase 12)."
    )
    parser.add_argument("--db", type=Path, help=argparse.SUPPRESS)
    sub = parser.add_subparsers(dest="comando", required=True)
    sub.add_parser("listar", help="Cada ejecución, con sus pasos y si terminó.")
    p = sub.add_parser("historial", help="Los checkpoints de una ejecución.")
    p.add_argument("id")
    sub.add_parser("grafo", help="El grafo en Mermaid.")
    p = sub.add_parser("auditoria", help="Quién hizo qué y quién aprobó (con --equipo).")
    p.add_argument("id")
    args = parser.parse_args(argv)

    if args.comando == "auditoria" and not args.equipo:
        parser.error("auditoria requiere --equipo.")

    if args.comando == "grafo":
        print(dibujar_equipo() if args.equipo else dibujar())
        return 0
    db = args.db or (EQUIPO_PATH if args.equipo else CHECKPOINTS_PATH)
    if not db.exists():
        tipo = "equipo" if args.equipo else "grafo"
        print(f"Error: no hay checkpoints en {db}; corre main.py --agent {tipo}.", file=sys.stderr)
        return 1
    with abrir_checkpointer(db) as saver:
        if args.equipo:
            agente = Equipo(None, [], checkpointer=saver)
        else:
            # Con el nodo de la práctica guiada: lee las ejecuciones con y sin verificar.
            agente = AgenteGrafo(None, [], checkpointer=saver, verificar=True)
        if args.comando == "listar":
            print("\n".join(listar(agente, saver)) or "No hay ejecuciones.")
            return 0
        if args.comando == "auditoria":
            lineas = auditoria(agente, args.id)
        else:
            lineas = historial(agente, args.id)
    if not lineas:
        print(f"Error: no hay una ejecución {args.id} en {db}.", file=sys.stderr)
        return 1
    print("\n".join(lineas))
    return 0


if __name__ == "__main__":
    sys.exit(main())
