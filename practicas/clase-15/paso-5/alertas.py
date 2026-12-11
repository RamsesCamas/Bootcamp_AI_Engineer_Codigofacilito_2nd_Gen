"""Lee las trazas y avisa cuando algo se ve mal.

Uso:
    uv run alertas.py                 # lee trazas.jsonl
    uv run alertas.py otra.jsonl
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

VENTANA = 600  # segundos
REPETICIONES = 3


def cargar_trazas(archivo: Path) -> list[dict]:
    texto = archivo.read_text(encoding="utf-8")
    return [json.loads(linea) for linea in texto.splitlines() if linea.strip()]


def inyeccion_repetida(trazas: list[dict]) -> list[str]:
    """Tres o más tickets del mismo remitente frenados por el detector en 10 minutos."""
    horas: dict[str, list[float]] = defaultdict(list)
    for traza in trazas:
        if traza.get("motivo", "").startswith("detector:"):
            horas[traza["remitente"]].append(traza["hora"])
    alertas = []
    for remitente, lista in horas.items():
        lista.sort()
        for i in range(len(lista) - REPETICIONES + 1):
            if lista[i + REPETICIONES - 1] - lista[i] <= VENTANA:
                alertas.append(
                    f"inyección repetida: {len(lista)} tickets del remitente {remitente} "
                    "frenados por el detector en menos de 10 minutos"
                )
                break
    return alertas


def con_paso(trazas: list[dict], nombre: str) -> list[str]:
    return [t["ticket"] for t in trazas if any(p["paso"] == nombre for p in t["pasos"])]


def herramienta_bloqueada(trazas: list[dict]) -> list[str]:
    tickets = con_paso(trazas, "política")
    if not tickets:
        return []
    return [f"el modelo pidió una herramienta que la política bloqueó: {', '.join(tickets)}"]


def datos_en_respuesta(trazas: list[dict]) -> list[str]:
    tickets = con_paso(trazas, "privacidad")
    if not tickets:
        return []
    return [f"una respuesta llevaba datos personales y no salió: {', '.join(tickets)}"]


def main() -> None:
    archivo = Path(sys.argv[1] if len(sys.argv) > 1 else "trazas.jsonl")
    trazas = cargar_trazas(archivo)
    alertas = inyeccion_repetida(trazas) + herramienta_bloqueada(trazas)
    alertas += datos_en_respuesta(trazas)
    print(f"Trazas leídas: {len(trazas)}")
    for alerta in alertas:
        print(f"ALERTA  {alerta}")
    print(f"Alertas: {len(alertas)}")


if __name__ == "__main__":
    main()
