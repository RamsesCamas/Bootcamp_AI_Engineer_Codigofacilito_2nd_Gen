"""El golden del agente: cada caso trae los hechos y la trayectoria esperados (Clase 13).

Un caso es una pregunta con lo que una respuesta correcta tiene que decir (`hechos`), las
herramientas que esperamos que use el agente, en orden (`herramientas`), y de dónde salen
los hechos (`fuente`). Los hechos los revisa un LLM como juez (`evals/juez.py`); la
trayectoria, el código (`evals/trayectoria.py`).
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_AGENTE = ROOT / "data" / "golden" / "agente_v1.jsonl"


class Caso(BaseModel):
    id: str
    categoria: str
    pregunta: str
    hechos: list[str] = Field(min_length=1)  # lo que una respuesta correcta tiene que decir
    herramientas: list[str]  # la trayectoria esperada, en orden; vacía si no hace falta ninguna
    fuente: str  # de dónde salen los hechos, para revisarlos cuando cambien los datos


def cargar_casos(path: Path = GOLDEN_AGENTE, ids: list[str] | None = None) -> list[Caso]:
    """Lee el golden, un caso por línea. Con `ids`, solo esos casos."""
    lineas = path.read_text(encoding="utf-8").splitlines()
    casos = [Caso.model_validate_json(linea) for linea in lineas if linea.strip()]
    vistos = [caso.id for caso in casos]
    repetidos = sorted({i for i in vistos if vistos.count(i) > 1})
    if repetidos:
        raise ValueError(f"ids repetidos en {path.name}: {', '.join(repetidos)}")
    if ids:
        faltan = sorted(set(ids) - set(vistos))
        if faltan:
            raise ValueError(f"no están en {path.name}: {', '.join(faltan)}")
        casos = [caso for caso in casos if caso.id in ids]
    return casos
