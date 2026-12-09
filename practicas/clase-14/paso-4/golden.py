"""El golden de la práctica: tickets y la clasificación que esperamos de cada uno."""

from __future__ import annotations

from pathlib import Path

from clasificador import Clasificacion

AQUI = Path(__file__).parent


class Caso(Clasificacion):
    id: str
    texto: str


def cargar_golden(archivo: Path = AQUI / "golden.jsonl") -> list[Caso]:
    lineas = archivo.read_text(encoding="utf-8").splitlines()
    return [Caso.model_validate_json(linea) for linea in lineas if linea.strip()]
