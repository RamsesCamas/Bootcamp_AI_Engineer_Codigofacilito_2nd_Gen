"""¿Le creemos al juez? Lo compara con respuestas calificadas a mano (Clase 13).

Uso:
    uv run scripts/calibrar_juez.py

Corre el juez sobre data/golden/juez_etiquetas_v1.jsonl (12 respuestas, unas 12 llamadas
al LLM) y reporta el acuerdo con la persona, la kappa de Cohen y cada desacuerdo.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # Para importar los paquetes del repo al correr como script.

from core.config import Settings  # noqa: E402
from core.llm_client import LLMClient  # noqa: E402
from evals.calibracion import (  # noqa: E402
    ETIQUETAS_JUEZ,
    Acuerdo,
    Etiqueta,
    acuerdo,
    cargar_etiquetas,
)
from evals.juez import juzgar  # noqa: E402

BATCH_MAX_RETRIES = 6  # Como compare_agents: aguanta el límite por minuto del free tier.


def calibrar(client: LLMClient, etiquetas: list[Etiqueta]) -> tuple[Acuerdo, list[str]]:
    """El acuerdo del juez con la persona y una línea por cada desacuerdo."""
    juez, desacuerdos = [], []
    for etiqueta in etiquetas:
        print(f"{etiqueta.id} ", end="", file=sys.stderr, flush=True)
        veredicto = juzgar(client, etiqueta.pregunta, etiqueta.respuesta, etiqueta.hechos)
        juez.append(veredicto.correcta)
        print("=" if veredicto.correcta == etiqueta.correcta else "≠", file=sys.stderr)
        if veredicto.correcta != etiqueta.correcta:
            persona = "correcta" if etiqueta.correcta else "incorrecta"
            dijo = "correcta" if veredicto.correcta else "incorrecta"
            desacuerdos.append(f"{etiqueta.id}: persona {persona}, juez {dijo}. {veredicto.razon}")
    return acuerdo([e.correcta for e in etiquetas], juez), desacuerdos


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compara el juez con las etiquetas de una persona."
    )
    parser.add_argument("--etiquetas", type=Path, default=ETIQUETAS_JUEZ, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    etiquetas = cargar_etiquetas(args.etiquetas)
    try:
        client = LLMClient.from_settings(Settings(fallbacks=[], max_retries=BATCH_MAX_RETRIES))
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    resultado, desacuerdos = calibrar(client, etiquetas)
    print(
        f"Acuerdo: {resultado.coinciden}/{resultado.n} ({resultado.porcentaje:.0%}) · "
        f"kappa {resultado.kappa:.2f}"
    )
    for linea in desacuerdos:
        print(f"- {linea}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
