"""Métricas de un clasificador (Clase 16): exactitud, F1, matriz de confusión y percentiles.

Trabajan con listas de etiquetas y de números, sin dependencias, para medir igual al LLM y
al modelo especializado.
"""

from __future__ import annotations

from collections.abc import Sequence

# Columna de la matriz para las respuestas que no son ninguna etiqueta ("urgente", "").
FUERA = "fuera"


def _pares(esperadas: Sequence[str], predichas: Sequence[str]) -> list[tuple[str, str]]:
    if len(esperadas) != len(predichas):
        raise ValueError(f"{len(esperadas)} esperadas y {len(predichas)} predichas.")
    if not esperadas:
        raise ValueError("No hay casos.")
    return list(zip(esperadas, predichas, strict=True))


def exactitud(esperadas: Sequence[str], predichas: Sequence[str]) -> float:
    """Fracción de casos en que la predicción es la esperada."""
    pares = _pares(esperadas, predichas)
    return sum(e == p for e, p in pares) / len(pares)


def f1_por_clase(
    esperadas: Sequence[str], predichas: Sequence[str], etiquetas: Sequence[str]
) -> dict[str, float]:
    """F1 de cada etiqueta: la media armónica de precisión y exhaustividad.

    Precisión: de las veces que dijo «falla», cuántas eran falla. Exhaustividad: de las
    fallas reales, cuántas encontró. Juntas, F1 = 2 · aciertos / (predichas + reales).
    """
    pares = _pares(esperadas, predichas)
    resultado = {}
    for etiqueta in etiquetas:
        aciertos = sum(e == p == etiqueta for e, p in pares)
        predichos = sum(p == etiqueta for _, p in pares)
        reales = sum(e == etiqueta for e, _ in pares)
        resultado[etiqueta] = 2 * aciertos / (predichos + reales) if aciertos else 0.0
    return resultado


def f1_macro(esperadas: Sequence[str], predichas: Sequence[str], etiquetas: Sequence[str]) -> float:
    """Promedio simple del F1 de cada etiqueta: todas pesan igual, tengan muchos o pocos casos."""
    por_clase = f1_por_clase(esperadas, predichas, etiquetas)
    return sum(por_clase.values()) / len(por_clase)


def matriz_confusion(
    esperadas: Sequence[str], predichas: Sequence[str], etiquetas: Sequence[str]
) -> dict[str, dict[str, int]]:
    """`matriz[real][predicha]`: cuántos casos de `real` se predijeron como `predicha`.

    La diagonal son los aciertos. Lo que no es ninguna etiqueta cuenta en la columna `fuera`.
    """
    matriz = {real: dict.fromkeys([*etiquetas, FUERA], 0) for real in etiquetas}
    for esperada, predicha in _pares(esperadas, predichas):
        matriz[esperada][predicha if predicha in etiquetas else FUERA] += 1
    return matriz


def formatear_matriz(matriz: dict[str, dict[str, int]]) -> str:
    """La matriz como tabla: una fila por etiqueta real y una columna por predicha. La
    columna `fuera` solo aparece si tiene algún caso."""
    reales = list(matriz)
    columnas = [*reales, *([FUERA] if any(fila[FUERA] for fila in matriz.values()) else [])]
    ancho = max(len(c) for c in [*columnas, "real"]) + 2
    lineas = ["real".ljust(ancho) + "".join(c.rjust(ancho) for c in columnas)]
    for real in reales:
        celdas = "".join(str(matriz[real][c]).rjust(ancho) for c in columnas)
        lineas.append(real.ljust(ancho) + celdas)
    return "\n".join(lineas)


def percentil(valores: Sequence[float], p: float) -> float:
    """Percentil `p` (de 0 a 100) con interpolación lineal, igual que `numpy.percentile`.

    p50 es la mediana: la mitad de las llamadas tarda menos. p95: solo 1 de cada 20 tarda más.
    """
    if not valores:
        raise ValueError("No hay valores.")
    if not 0 <= p <= 100:
        raise ValueError(f"El percentil va de 0 a 100, no {p}.")
    ordenados = sorted(valores)
    posicion = (len(ordenados) - 1) * p / 100
    abajo = int(posicion)
    arriba = min(abajo + 1, len(ordenados) - 1)
    return ordenados[abajo] + (ordenados[arriba] - ordenados[abajo]) * (posicion - abajo)
