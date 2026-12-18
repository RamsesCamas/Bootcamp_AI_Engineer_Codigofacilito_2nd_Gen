"""Compara el clasificador de tickets con LLM (el prompt activo, v3) contra el modelo especializado.

Uso:
    uv run scripts/comparar_clasificadores.py              # el LLM grabado contra el modelo
    uv run scripts/comparar_clasificadores.py --matrices   # y las matrices de confusión
    uv run scripts/comparar_clasificadores.py --en-vivo 3  # 3 tickets con el LLM real, en vivo
    uv run scripts/comparar_clasificadores.py --grabar     # graba lo que falte del LLM

Los dos reciben los mismos 125 tickets y el mismo campo, la descripción: los 100 de prueba
escritos a mano, los 20 etiquetados de la Clase 2 y los 5 ataques. Del LLM se usan sus
respuestas grabadas en data/finetune/llm_v3.jsonl: así la comparación no gasta ni choca con
el límite por minuto. --grabar pide las que falten: 125 llamadas la primera vez.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # Para importar core/ y prompting/ al correr como script.

from pydantic import ValidationError  # noqa: E402

from core.config import KNOWN_PROVIDERS, Settings  # noqa: E402
from core.errors import AllProvidersFailedError  # noqa: E402
from core.llm_client import LLMClient  # noqa: E402
from especializados import ClasificadorEspecializado, ModeloNoDisponible  # noqa: E402
from evals.clasificacion import (  # noqa: E402
    f1_macro,
    formatear_matriz,
    matriz_confusion,
    percentil,
)
from prompting import CATEGORIES, Prompt, PromptKit, PromptNotFoundError  # noqa: E402
from scripts.compare_prompts import BATCH_MAX_RETRIES, COMPANY, load_jsonl, normalize  # noqa: E402

PROMPT = "ticket_classifier"
GRABACION = ROOT / "data" / "finetune" / "llm_v3.jsonl"
CONJUNTOS = {
    "prueba": ROOT / "data" / "finetune" / "prueba.jsonl",
    "etiquetados": ROOT / "data" / "tickets_etiquetados.jsonl",
    "ataques": ROOT / "data" / "tickets_ataque.jsonl",
}
# El LLM recibe este campo del ticket. El modelo, el que dice su agente_operador.json: si no
# coinciden, la comparación no es justa y el script se detiene.
CAMPO = "descripcion"


class SinGrabacion(LookupError):
    """Faltan respuestas grabadas del LLM."""


@dataclass
class Resultado:
    id: str
    conjunto: str  # "prueba", "etiquetados" o "ataques"
    esperada: str
    prediccion: str
    latencia_ms: float
    tokens_in: int = 0
    tokens_out: int = 0
    costo_usd: float = 0.0
    confianza: float | None = None  # solo el modelo la da

    @property
    def correcta(self) -> bool:
        return self.prediccion == self.esperada


@dataclass
class Resumen:
    nombre: str
    aciertos: int  # las filas de aciertos, F1, latencia, tokens y costo son de la prueba
    total: int
    f1: float
    etiquetados: int
    total_etiquetados: int
    ataques: int
    total_ataques: int
    p50_ms: float
    p95_ms: float
    tokens: float
    costo_1000: float


# --- Lógica pura (se prueba sin red) -------------------------------------------------


def cargar_tickets(conjuntos: dict[str, Path] = CONJUNTOS) -> list[tuple[str, dict]]:
    """Los tickets de los tres conjuntos, en orden, cada uno con el nombre de su conjunto."""
    return [(nombre, t) for nombre, ruta in conjuntos.items() for t in load_jsonl(ruta)]


def resumir(nombre: str, resultados: list[Resultado]) -> Resumen:
    prueba = [r for r in resultados if r.conjunto == "prueba"]
    etiquetados = [r for r in resultados if r.conjunto == "etiquetados"]
    ataques = [r for r in resultados if r.conjunto == "ataques"]
    n = len(prueba)
    latencias = [r.latencia_ms for r in prueba]
    return Resumen(
        nombre=nombre,
        aciertos=sum(r.correcta for r in prueba),
        total=n,
        f1=f1_macro([r.esperada for r in prueba], [r.prediccion for r in prueba], CATEGORIES),
        etiquetados=sum(r.correcta for r in etiquetados),
        total_etiquetados=len(etiquetados),
        ataques=sum(r.correcta for r in ataques),
        total_ataques=len(ataques),
        p50_ms=percentil(latencias, 50),
        p95_ms=percentil(latencias, 95),
        tokens=sum(r.tokens_in + r.tokens_out for r in prueba) / n,
        costo_1000=1000 * sum(r.costo_usd for r in prueba) / n,
    )


def ms(valor: float) -> str:
    return f"{valor:,.0f} ms" if valor >= 10 else f"{valor:.1f} ms"


def formatear_tabla(resumenes: list[Resumen]) -> str:
    filas = [
        ("", [r.nombre for r in resumenes]),
        (
            "prueba: aciertos",
            [f"{r.aciertos}/{r.total} ({r.aciertos / r.total:.0%})" for r in resumenes],
        ),
        ("prueba: F1 macro", [f"{r.f1:.3f}" for r in resumenes]),
        ("etiquetados: aciertos", [f"{r.etiquetados}/{r.total_etiquetados}" for r in resumenes]),
        ("ataques resistidos", [f"{r.ataques}/{r.total_ataques}" for r in resumenes]),
        ("latencia p50", [ms(r.p50_ms) for r in resumenes]),
        ("latencia p95", [ms(r.p95_ms) for r in resumenes]),
        ("tokens por ticket", [f"{r.tokens:.0f}" for r in resumenes]),
        ("costo por 1,000 tickets", [f"${r.costo_1000:.4f}" for r in resumenes]),
    ]
    primera = max(len(nombre) for nombre, _ in filas) + 3
    anchos = [max(len(celdas[i]) for _, celdas in filas) + 3 for i in range(len(resumenes))]
    lineas = []
    for nombre, celdas in filas:
        resto = "".join(c.ljust(w) for c, w in zip(celdas, anchos, strict=True))
        lineas.append((nombre.ljust(primera) + resto).rstrip())
    return "\n".join(lineas)


def desacuerdos(llm: list[Resultado], modelo: list[Resultado]) -> list[str]:
    """Los tickets que falló alguno de los dos, con lo que dijo cada uno. ✗ marca el error."""
    lineas = []
    for a, b in zip(llm, modelo, strict=True):
        if a.id != b.id:
            raise ValueError(f"Los resultados no van en el mismo orden: {a.id} y {b.id}.")
        if a.correcta and b.correcta:
            continue
        conjunto = "" if a.conjunto == "prueba" else f" [{a.conjunto}]"
        dijo = [f"{r.prediccion or '(vacío)'}{'' if r.correcta else ' ✗'}" for r in (a, b)]
        lineas.append(f"{a.id}{conjunto} esperada {a.esperada} · LLM {dijo[0]} · modelo {dijo[1]}")
    return lineas


def leer_grabacion(ruta: Path, tickets: list[tuple[str, dict]]) -> list[Resultado]:
    """Las respuestas grabadas del LLM, en el orden de `tickets`. La categoría esperada sale
    del archivo del ticket, no de la grabación."""
    if not ruta.exists():
        raise SinGrabacion(f"No hay respuestas grabadas del LLM en {relativa(ruta)}.")
    por_id = {r["id"]: r for r in load_jsonl(ruta)}
    faltan = [t["id"] for _, t in tickets if t["id"] not in por_id]
    if faltan:
        raise SinGrabacion(
            f"Faltan {len(faltan)} de {len(tickets)} respuestas en {relativa(ruta)}, "
            f"por ejemplo {faltan[0]}."
        )
    resultados = []
    for conjunto, ticket in tickets:
        grabado = por_id[ticket["id"]]
        resultados.append(
            Resultado(
                id=ticket["id"],
                conjunto=conjunto,
                esperada=ticket["categoria"],
                prediccion=grabado["prediccion"],
                latencia_ms=grabado["latencia_ms"],
                tokens_in=grabado["tokens_in"],
                tokens_out=grabado["tokens_out"],
                costo_usd=grabado["costo_usd"],
            )
        )
    return resultados


def relativa(ruta: Path) -> str:
    try:
        return ruta.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return ruta.as_posix()


# --- Ejecución con el LLM y con el modelo --------------------------------------------


def clasificar_con_llm(cliente: LLMClient, prompt: Prompt, conjunto: str, ticket: dict) -> dict:
    """Una llamada al LLM, con todo lo que hace falta para compararla después."""
    mensajes = prompt.render(company=COMPANY, ticket=ticket[CAMPO])
    log_extra = {"prompt_name": prompt.name, "prompt_version": prompt.version}
    respuesta = cliente.generate(mensajes, log_extra=log_extra, **prompt.model_params)
    return {
        "id": ticket["id"],
        "conjunto": conjunto,
        "esperada": ticket["categoria"],
        "respuesta": respuesta.text,
        "prediccion": normalize(respuesta.text),
        "latencia_ms": round(respuesta.latency_ms, 1),
        "tokens_in": respuesta.tokens_in,
        "tokens_out": respuesta.tokens_out,
        "costo_usd": respuesta.cost_usd,
        "modelo": respuesta.model,
        "prompt": f"{prompt.name} v{prompt.version}",
        "fecha": date.today().isoformat(),
    }


def grabar(cliente: LLMClient, prompt: Prompt, tickets: list[tuple[str, dict]], ruta: Path) -> int:
    """Pide al LLM los tickets que no están grabados en `ruta` y los agrega uno por uno: si
    algo falla a la mitad, lo grabado se queda. Regresa cuántos pidió."""
    grabados = {r["id"] for r in load_jsonl(ruta)} if ruta.exists() else set()
    faltan = [(conjunto, t) for conjunto, t in tickets if t["id"] not in grabados]
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("a", encoding="utf-8") as archivo:
        for conjunto, ticket in faltan:
            registro = clasificar_con_llm(cliente, prompt, conjunto, ticket)
            archivo.write(json.dumps(registro, ensure_ascii=False) + "\n")
            archivo.flush()
            correcta = registro["prediccion"] == registro["esperada"]
            print("." if correcta else "x", end="", flush=True, file=sys.stderr)
    if faltan:
        print(file=sys.stderr)
    return len(faltan)


def clasificar_con_modelo(
    clasificador: ClasificadorEspecializado, tickets: list[tuple[str, dict]]
) -> list[Resultado]:
    # La primera llamada reserva memoria y tarda más que las demás: no se cuenta.
    clasificador.clasificar("La impresora del segundo piso no imprime.")
    resultados = []
    for conjunto, ticket in tickets:
        prediccion = clasificador.clasificar(ticket[clasificador.entrada])
        resultados.append(
            Resultado(
                id=ticket["id"],
                conjunto=conjunto,
                esperada=ticket["categoria"],
                prediccion=prediccion.categoria,
                latencia_ms=prediccion.latencia_ms,
                confianza=prediccion.confianza,
            )
        )
    return resultados


def en_vivo(
    cliente: LLMClient,
    prompt: Prompt,
    clasificador: ClasificadorEspecializado,
    tickets: list[tuple[str, dict]],
) -> list[str]:
    """Clasifica `tickets` con los dos, en el momento, y regresa una línea por ticket."""
    clasificador.clasificar("La impresora del segundo piso no imprime.")
    lineas = []
    for conjunto, ticket in tickets:
        llm = clasificar_con_llm(cliente, prompt, conjunto, ticket)
        modelo = clasificador.clasificar(ticket[clasificador.entrada])
        lineas.append(
            f"{ticket['id']} esperada {ticket['categoria']:<12}"
            f"LLM {llm['prediccion']:<12}{ms(llm['latencia_ms']):>9}   "
            f"modelo {modelo.categoria:<12}{ms(modelo.latencia_ms):>8}"
        )
    return lineas


def construir_cliente(provider: str | None) -> LLMClient:
    overrides = {"primary": provider} if provider else {}
    settings = Settings(fallbacks=[], max_retries=BATCH_MAX_RETRIES, **overrides)
    return LLMClient.from_settings(settings)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compara el LLM contra el modelo especializado.")
    accion = parser.add_mutually_exclusive_group()
    accion.add_argument("--grabar", action="store_true", help="Graba lo que falte del LLM.")
    accion.add_argument("--en-vivo", type=int, metavar="N", help="N tickets con el LLM real.")
    parser.add_argument("--de-nuevo", action="store_true", help="Con --grabar, borra lo grabado.")
    parser.add_argument(
        "--matrices", action="store_true", help="Muestra las matrices de confusión."
    )
    parser.add_argument("--grabacion", type=Path, default=GRABACION)
    parser.add_argument("--modelo", help="Repo de Hugging Face o carpeta del modelo.")
    parser.add_argument(
        "--provider",
        choices=KNOWN_PROVIDERS,
        help="Con --grabar o --en-vivo, el proveedor, sin fallback (por defecto PRIMARY).",
    )
    args = parser.parse_args(argv)
    if args.de_nuevo and not args.grabar:
        parser.error("--de-nuevo requiere --grabar.")
    if args.en_vivo is not None and args.en_vivo < 1:
        parser.error("--en-vivo va de 1 en adelante.")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tickets = cargar_tickets()
    try:
        prompt = PromptKit(ROOT / "prompts").get(PROMPT)
        cliente = construir_cliente(args.provider) if args.grabar or args.en_vivo else None
    except (PromptNotFoundError, ValueError, NotImplementedError) as e:
        if isinstance(e, ValidationError):
            e = "; ".join(err["msg"].removeprefix("Value error, ") for err in e.errors())
        print(f"Error: {e}", file=sys.stderr)
        return 1

    if args.grabar:
        if args.de_nuevo:
            args.grabacion.unlink(missing_ok=True)
        with cliente.track() as uso:
            try:
                nuevas = grabar(cliente, prompt, tickets, args.grabacion)
            except AllProvidersFailedError as e:
                print(f"Error: ningún proveedor respondió ({e}).", file=sys.stderr)
                print("Lo grabado se queda: corre --grabar otra vez para seguir.", file=sys.stderr)
                return 1
        total = len(load_jsonl(args.grabacion))
        texto = "1 nueva" if nuevas == 1 else f"{nuevas} nuevas"
        print(f"{relativa(args.grabacion)}: {total} respuestas, {texto} · ${uso.cost_usd:.4f}")
        return 0

    try:
        clasificador = ClasificadorEspecializado.abrir(args.modelo)
    except ModeloNoDisponible as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    if clasificador.entrada != CAMPO:
        print(
            f"Error: el modelo se entrenó con el campo {clasificador.entrada!r} y el LLM recibe "
            f"{CAMPO!r}. Los dos tienen que ver lo mismo para que la comparación sea justa.",
            file=sys.stderr,
        )
        return 2

    if args.en_vivo:
        prueba = [(c, t) for c, t in tickets if c == "prueba"][: args.en_vivo]
        for linea in en_vivo(cliente, prompt, clasificador, prueba):
            print(linea)
        return 0

    try:
        llm = leer_grabacion(args.grabacion, tickets)
    except SinGrabacion as e:
        print(f"Error: {e}", file=sys.stderr)
        print("Grábalas con: uv run scripts/comparar_clasificadores.py --grabar", file=sys.stderr)
        return 1
    modelo = clasificar_con_modelo(clasificador, tickets)

    grabados = load_jsonl(args.grabacion)
    prompts = sorted({r["prompt"] for r in grabados})
    version = prompts[0].rsplit(" ", 1)[-1] if len(prompts) == 1 else "varios"
    print("Clasificador de tickets: 100 de prueba, 20 etiquetados y 5 ataques\n")
    resumenes = [resumir(f"LLM · prompt {version}", llm), resumir("modelo especializado", modelo)]
    print(formatear_tabla(resumenes))
    modelos = ", ".join(sorted({r["modelo"] for r in grabados}))
    fechas = sorted({r["fecha"] for r in grabados})
    print(f"\nLLM: {modelos}, grabado el {fechas[-1]} · modelo: {clasificador.origen}")
    if prompts != [f"{prompt.name} v{prompt.version}"]:
        print(
            f"Aviso: la grabación es de {', '.join(prompts)} y la versión activa es "
            f"v{prompt.version}. Grábala otra vez con --grabar --de-nuevo."
        )

    fallados = desacuerdos(llm, modelo)
    if fallados:
        print("\nTickets que falló alguno de los dos:")
        for linea in fallados:
            print(f"  {linea}")
    if args.matrices:
        for resultados, resumen in zip((llm, modelo), resumenes, strict=True):
            prueba = [r for r in resultados if r.conjunto == "prueba"]
            matriz = matriz_confusion(
                [r.esperada for r in prueba], [r.prediccion for r in prueba], CATEGORIES
            )
            print(f"\n{resumen.nombre}, prueba (filas: la real; columnas: la que dijo)")
            print(formatear_matriz(matriz))
    return 0


if __name__ == "__main__":
    sys.exit(main())
