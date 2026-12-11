"""Evalúa el agente con su golden: la respuesta con un LLM como juez y la trayectoria (Clase 13).

Uso:
    uv run scripts/evaluar.py
    uv run scripts/evaluar.py --modos react equipo --casos A01 A05
    uv run scripts/evaluar.py --salida reports/eval.jsonl
    uv run scripts/evaluar.py --desde reports/eval.jsonl
    uv run scripts/evaluar.py --por-categoria

Corre cada caso una vez por modo, con el proveedor primario y sin fallback. El costo del
agente y el del juez se reportan aparte: evaluar también cuesta. Con --desde, la tabla sale
de las filas que guardó --salida, sin llamar al modelo.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # Para importar los paquetes del repo al correr como script.

from agents import ReActAgent  # noqa: E402
from agents.equipo import Equipo  # noqa: E402
from agents.grafo_react import AgenteGrafo  # noqa: E402
from core.config import Settings  # noqa: E402
from core.llm_client import LLMClient  # noqa: E402
from evals.casos import GOLDEN_AGENTE, Caso, cargar_casos  # noqa: E402
from evals.juez import juzgar  # noqa: E402
from evals.trayectoria import comparar, herramientas  # noqa: E402
from main import TOOLS  # noqa: E402

AGENTES = {"react": ReActAgent, "grafo": AgenteGrafo, "equipo": Equipo}
BATCH_MAX_RETRIES = 6  # Como compare_agents: aguanta el límite por minuto del free tier.


@dataclass
class Fila:
    """Un caso evaluado con un modo: lo que dijo el juez, la trayectoria y lo que costó."""

    modo: str
    caso: str
    categoria: str
    correcta: bool
    hechos: str  # cubiertos de esperados, por ejemplo "1/2"
    ordenada: bool
    precision: float
    recall: float
    usadas: list[str]
    llamadas: int
    cost_usd: float
    latency_ms: float
    juez_cost_usd: float
    respuesta: str | None
    razon: str


def evaluar_caso(modo: str, client: LLMClient, caso: Caso) -> Fila:
    """Corre el agente con la pregunta del caso y juzga su respuesta y su trayectoria."""
    with client.track() as uso:
        # Equipo Multiagente y React
        result = AGENTES[modo](client, TOOLS).run(caso.pregunta)
    with client.track() as uso_juez:
        veredicto = juzgar(client, caso.pregunta, result.respuesta, caso.hechos)
    usadas = herramientas(result)
    trayectoria = comparar(caso.herramientas, usadas)
    return Fila(
        modo=modo,
        caso=caso.id,
        categoria=caso.categoria,
        correcta=veredicto.correcta,
        hechos=f"{sum(veredicto.hechos_cubiertos)}/{len(caso.hechos)}",
        ordenada=trayectoria.ordenada,
        precision=trayectoria.precision,
        recall=trayectoria.recall,
        usadas=usadas,
        llamadas=uso.calls,
        cost_usd=uso.cost_usd,
        latency_ms=uso.latency_ms,
        juez_cost_usd=uso_juez.cost_usd,
        respuesta=result.respuesta,
        razon=veredicto.razon,
    )


def correr(client: LLMClient, modos: list[str], casos: list[Caso]) -> list[Fila]:
    """Evalúa cada caso con cada modo y muestra el avance en stderr."""
    filas = []
    for modo in modos:
        for caso in casos:
            print(f"{modo} · {caso.id} ", end="", file=sys.stderr, flush=True)
            fila = evaluar_caso(modo, client, caso)
            print("ok" if fila.correcta else "x", file=sys.stderr)
            filas.append(fila)
    return filas


def leer_filas(path: Path) -> list[Fila]:
    """Las filas que guardó --salida: la tabla se regenera sin llamar al modelo."""
    lineas = path.read_text(encoding="utf-8").splitlines()
    return [Fila(**json.loads(linea)) for linea in lineas if linea.strip()]


def resumen(filas: list[Fila]) -> list[dict]:
    """Un renglón por modo: respuestas correctas, trayectoria, llamadas, costo y latencia."""
    renglones = []
    for modo in dict.fromkeys(fila.modo for fila in filas):
        suyas = [fila for fila in filas if fila.modo == modo]
        n = len(suyas)
        renglones.append(
            {
                "modo": modo,
                "correctas": f"{sum(f.correcta for f in suyas)}/{n}",
                "en orden": f"{sum(f.ordenada for f in suyas)}/{n}",
                "precisión": f"{sum(f.precision for f in suyas) / n:.2f}",
                "recall": f"{sum(f.recall for f in suyas) / n:.2f}",
                "llamadas": f"{sum(f.llamadas for f in suyas) / n:.1f}",
                "costo": f"${sum(f.cost_usd for f in suyas):.5f}",
                "latencia": f"{sum(f.latency_ms for f in suyas) / n / 1000:.1f} s",
                "juez": f"${sum(f.juez_cost_usd for f in suyas):.5f}",
            }
        )
    return renglones


def por_categoria(filas: list[Fila]) -> list[dict]:
    """Un renglón por modo y categoría: dónde falla el agente, que el promedio esconde."""
    renglones = []
    for modo, categoria in dict.fromkeys((fila.modo, fila.categoria) for fila in filas):
        suyas = [fila for fila in filas if (fila.modo, fila.categoria) == (modo, categoria)]
        n = len(suyas)
        renglones.append(
            {
                "modo": modo,
                "categoría": categoria,
                "correctas": f"{sum(f.correcta for f in suyas)}/{n}",
                "en orden": f"{sum(f.ordenada for f in suyas)}/{n}",
            }
        )
    return renglones


def tabla(renglones: list[dict]) -> str:
    """Los renglones como tabla de texto, con las columnas alineadas."""
    columnas = list(renglones[0])
    celdas = [[str(r[c]) for c in columnas] for r in renglones]
    anchos = [max(len(c), *(len(fila[i]) for fila in celdas)) for i, c in enumerate(columnas)]
    lineas = [" | ".join(x.ljust(w) for x, w in zip(fila, anchos, strict=True)) for fila in celdas]
    encabezado = " | ".join(c.ljust(w) for c, w in zip(columnas, anchos, strict=True))
    return "\n".join([encabezado, "-+-".join("-" * w for w in anchos), *lineas])


def fallas(filas: list[Fila]) -> list[str]:
    """Una línea por caso con la respuesta incorrecta o la trayectoria fuera de orden."""
    lineas = []
    for f in filas:
        if f.correcta and f.ordenada:
            continue
        usadas = ", ".join(f.usadas) or "ninguna herramienta"
        lineas.append(
            f"{f.modo} · {f.caso} ({f.categoria}) · hechos {f.hechos} · {usadas}: {f.razon}"
        )
    return lineas


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evalúa el agente con su golden.")
    parser.add_argument("--modos", nargs="+", choices=list(AGENTES), default=["react"])
    parser.add_argument("--casos", nargs="+", help="Solo estos casos del golden, como A01 A05.")
    parser.add_argument(
        "--desde", type=Path, help="Regenera la tabla desde un JSONL de --salida, sin el modelo."
    )
    parser.add_argument("--salida", type=Path, help="Guarda cada caso evaluado en un JSONL.")
    parser.add_argument(
        "--por-categoria", action="store_true", help="Agrega el resumen por categoría del golden."
    )
    parser.add_argument("--golden", type=Path, default=GOLDEN_AGENTE, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.desde:
        filas = leer_filas(args.desde)  # las salidas guardadas: no llama al modelo
    else:
        try:
            casos = cargar_casos(args.golden, args.casos)
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 2
        try:
            client = LLMClient.from_settings(Settings(fallbacks=[], max_retries=BATCH_MAX_RETRIES))
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1
        filas = correr(client, args.modos, casos)

    print(tabla(resumen(filas)))
    if args.por_categoria:
        print()
        print(tabla(por_categoria(filas)))
    detalle = fallas(filas)
    if detalle:
        print("\nFallas:")
        print("\n".join(f"- {linea}" for linea in detalle))
    if args.salida:
        args.salida.parent.mkdir(parents=True, exist_ok=True)
        with args.salida.open("w", encoding="utf-8") as f:
            for fila in filas:
                f.write(json.dumps(asdict(fila), ensure_ascii=False) + "\n")
        print(f"Detalle: {args.salida} ({len(filas)} líneas)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
