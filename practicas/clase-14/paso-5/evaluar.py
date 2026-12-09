"""Evalúa el clasificador con el golden y, si se le pide, lo compara contra una base.

Uso:
    uv run evaluar.py                                     # LLM falso, prompt v1
    uv run evaluar.py --guardar base/falso-v1.json        # guarda el resultado como base
    uv run evaluar.py --prompt v2 --contra base/falso-v1.json
    uv run evaluar.py --llm grabado                       # respuestas reales grabadas
    uv run evaluar.py --llm real --repeticiones 3 --umbral 0.8    # 30 llamadas al LLM
Sale con código 1 si la puerta no pasa: hay regresiones contra la base, o el porcentaje de
correctas queda debajo del umbral.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from clasificador import Clasificacion, RespuestaInvalida, clasificar
from golden import Caso, cargar_golden
from grabadora import LLMGrabado, SinGrabacion
from llm import LLM, LLMFalso, LLMReal

AQUI = Path(__file__).parent


@dataclass
class Resultado:
    caso: Caso
    obtenida: Clasificacion | None  # la respuesta más común; None si ninguna se pudo leer
    aciertos: int
    repeticiones: int

    @property
    def pasa(self) -> bool:
        return self.aciertos * 2 > self.repeticiones  # acierta en la mayoría


def evaluar_caso(caso: Caso, llm: LLM, version: str, repeticiones: int = 1) -> Resultado:
    obtenidas: list[Clasificacion | None] = []
    for _ in range(repeticiones):
        try:
            obtenidas.append(clasificar(caso.texto, llm, version))
        except RespuestaInvalida:
            obtenidas.append(None)
    esperada = Clasificacion(categoria=caso.categoria, prioridad=caso.prioridad)
    aciertos = sum(obtenida == esperada for obtenida in obtenidas)
    leidas = [(o.categoria, o.prioridad) for o in obtenidas if o is not None]
    obtenida = None
    if leidas:
        categoria, prioridad = Counter(leidas).most_common(1)[0][0]
        obtenida = Clasificacion(categoria=categoria, prioridad=prioridad)
    return Resultado(caso, obtenida, aciertos, repeticiones)


def comparar(base: dict, ahora: dict) -> tuple[list[str], list[str]]:
    """Regresiones: pasaban en la base y ya no. Mejoras: al revés."""
    regresiones = [c for c, pasa in ahora.items() if base.get(c) is True and not pasa]
    mejoras = [c for c, pasa in ahora.items() if base.get(c) is False and pasa]
    return regresiones, mejoras


def crear_llm(nombre: str, version: str) -> LLM:
    if nombre == "falso":
        return LLMFalso(semilla=0)
    if nombre == "grabado":
        return LLMGrabado(AQUI / "grabaciones" / f"{version}.json")
    return LLMReal()


def etiqueta(clasificacion: Clasificacion | None) -> str:
    if clasificacion is None:
        return "ilegible"
    return f"{clasificacion.categoria} · {clasificacion.prioridad}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evalúa el clasificador con el golden.")
    parser.add_argument("--llm", choices=["falso", "grabado", "real"], default="falso")
    parser.add_argument("--prompt", default="v1", help="versión del prompt: v1 o v2")
    parser.add_argument("--repeticiones", type=int, default=1)
    parser.add_argument("--guardar", type=Path, help="guarda el resultado como base")
    parser.add_argument("--contra", type=Path, help="compara contra una base guardada")
    parser.add_argument("--umbral", type=float, help="mínimo de correctas, de 0 a 1")
    args = parser.parse_args()
    if args.umbral is not None and not 0 <= args.umbral <= 1:
        parser.error("--umbral va de 0 a 1, por ejemplo 0.8.")
    if args.repeticiones < 1:
        parser.error("--repeticiones debe ser 1 o más.")

    llm = crear_llm(args.llm, args.prompt)
    casos = cargar_golden()
    veces = "1 repetición" if args.repeticiones == 1 else f"{args.repeticiones} repeticiones"
    print(f"Prompt {args.prompt} · LLM {args.llm} · {len(casos)} casos · {veces}\n")
    print(f"{'caso':<6}{'esperado':<23}{'obtenido':<23}aciertos")
    resultados = []
    for caso in casos:
        try:
            r = evaluar_caso(caso, llm, args.prompt, args.repeticiones)
        except SinGrabacion as error:
            sys.exit(f"\n{error}")  # sale con código 1 y el mensaje dice cómo grabar
        resultados.append(r)
        esperado = f"{caso.categoria} · {caso.prioridad}"
        obtenido, marca = etiqueta(r.obtenida), "ok" if r.pasa else "x"
        print(f"{caso.id:<6}{esperado:<23}{obtenido:<23}{r.aciertos}/{r.repeticiones}  {marca}")

    total = len(resultados)
    correctas = sum(r.pasa for r in resultados)
    porcentaje = correctas / total
    leidos = [r for r in resultados if r.obtenida is not None]
    categoria = sum(r.obtenida.categoria == r.caso.categoria for r in leidos)
    prioridad = sum(r.obtenida.prioridad == r.caso.prioridad for r in leidos)
    print(
        f"\nCorrectas: {correctas}/{total} ({porcentaje:.0%}) · "
        f"categoría {categoria}/{total} · prioridad {prioridad}/{total}"
    )
    ahora = {r.caso.id: r.pasa for r in resultados}

    if args.guardar:
        base = {"prompt": args.prompt, "llm": args.llm, "correctas": correctas, "total": total}
        base["casos"] = ahora
        args.guardar.parent.mkdir(parents=True, exist_ok=True)
        args.guardar.write_text(json.dumps(base, ensure_ascii=False, indent=2) + "\n", "utf-8")
        print(f"Guardado en {args.guardar.as_posix()}")

    fallas = []
    if args.contra:
        base = json.loads(args.contra.read_text(encoding="utf-8"))
        regresiones, mejoras = comparar(base["casos"], ahora)
        print(f"\nContra {args.contra.as_posix()} ({base['correctas']}/{base['total']}):")
        print(f"  Regresiones: {', '.join(regresiones) or 'ninguna'}")
        print(f"  Mejoras: {', '.join(mejoras) or 'ninguna'}")
        if regresiones:
            n = len(regresiones)
            fallas.append("1 regresión" if n == 1 else f"{n} regresiones")
    if args.umbral is not None and porcentaje < args.umbral:
        fallas.append(f"{porcentaje:.0%} de correctas, el mínimo es {args.umbral:.0%}")
    if args.contra or args.umbral is not None:
        if fallas:
            print(f"\nPuerta: no pasa ({'; '.join(fallas)}).")
            sys.exit(1)
        print("\nPuerta: pasa.")


if __name__ == "__main__":
    main()
