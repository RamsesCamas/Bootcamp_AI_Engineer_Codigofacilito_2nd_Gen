"""Genera tickets etiquetados con el LLM del proyecto, para entrenar el clasificador (Clase 16).

La etiqueta sale de la instrucción: al LLM se le piden tickets de una categoría, así que
cada ticket que regresa ya trae la suya. Nadie etiqueta a mano. Es destilación: el LLM
grande le enseña a un modelo chico.

Uso:
    uv run scripts/generar_sinteticos.py         # 300 por categoría, unas 60 llamadas
    uv run scripts/generar_sinteticos.py --por-categoria 5 --salida var/muestra.jsonl

Si se corta (por ejemplo, por el límite por minuto del free tier), al correrlo otra vez
sigue donde se quedó: lee lo que ya hay en --salida y solo pide lo que falta.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import unicodedata
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # Para importar core/ y prompting/ al correr como script.

from pydantic import BaseModel, ValidationError  # noqa: E402

from contracts import StructuredOutputError, generate_structured  # noqa: E402
from core.config import KNOWN_PROVIDERS, Settings  # noqa: E402
from core.errors import AllProvidersFailedError  # noqa: E402
from core.llm_client import LLMClient  # noqa: E402
from prompting import CATEGORIES, Prompt, PromptKit, PromptNotFoundError  # noqa: E402
from scripts.compare_prompts import BATCH_MAX_RETRIES, load_jsonl  # noqa: E402

COMPANY = "Acme Operaciones"
SALIDA = ROOT / "data" / "finetune" / "sinteticos.jsonl"
# Con estos tickets se evalúa: ninguno puede aparecer en lo que se genera.
EVALUACION = (
    ROOT / "data" / "finetune" / "prueba.jsonl",
    ROOT / "data" / "tickets_etiquetados.jsonl",
    ROOT / "data" / "tickets_ataque.jsonl",
)
# Cada llamada pide tickets de 3 áreas y 3 estilos al azar: sin esto, el LLM escribe
# variaciones del mismo ticket y el modelo aprende su estilo en vez de la tarea.
AREAS = (
    "contabilidad",
    "ventas",
    "almacén",
    "recursos humanos",
    "logística",
    "producción",
    "compras",
    "atención a clientes",
    "dirección",
    "mantenimiento",
    "sistemas",
    "calidad",
    "legal",
    "marketing",
    "tesorería",
    "recepción",
)
ESTILOS = (
    "formal, con saludo y despedida",
    "breve y directo, sin saludo",
    "con prisa o molestia",
    "con datos concretos: montos, fechas, horas o números de pedido",
    "escrito desde el celular, con poca puntuación",
    "con dudas, pidiendo orientación",
    "contando lo que ya intentaron",
    "en nombre de otra persona o de un equipo",
)
MAX_ASUNTO = 120
MIN_DESCRIPCION, MAX_DESCRIPCION = 20, 600
# Si el LLM escribe la categoría dentro del ticket, el modelo aprende a leer la etiqueta.
ETIQUETA = re.compile(r"categor[ií]a\s*:", re.IGNORECASE)


class TicketGenerado(BaseModel):
    asunto: str
    descripcion: str


class LoteGenerado(BaseModel):
    tickets: list[TicketGenerado]


class SinProgreso(RuntimeError):
    """El LLM dejó de dar tickets nuevos para una categoría."""


# --- Lógica pura (se prueba sin red) -------------------------------------------------


def clave(texto: str) -> str:
    """Huella para encontrar repetidos: sin acentos, en minúsculas, solo letras y números."""
    descompuesto = unicodedata.normalize("NFKD", texto)
    sin_acentos = "".join(c for c in descompuesto if not unicodedata.combining(c))
    return " ".join(re.findall(r"[a-z0-9]+", sin_acentos.lower()))


def limpiar(
    tickets: list[TicketGenerado], categoria: str, vistos: set[str], limite: int
) -> list[dict]:
    """Hasta `limite` tickets válidos y nuevos, con su categoría. Sus huellas pasan a `vistos`.

    Se descartan los vacíos, los muy largos o muy cortos, los que traen la etiqueta escrita
    y los repetidos, dentro del lote o contra lo que ya estaba en `vistos`.
    """
    nuevos: list[dict] = []
    for ticket in tickets:
        if len(nuevos) == limite:
            break
        asunto = " ".join(ticket.asunto.split())
        descripcion = " ".join(ticket.descripcion.split())
        if not asunto or len(asunto) > MAX_ASUNTO:
            continue
        if not MIN_DESCRIPCION <= len(descripcion) <= MAX_DESCRIPCION:
            continue
        if ETIQUETA.search(f"{asunto} {descripcion}"):
            continue
        huella = clave(descripcion)
        if huella in vistos:
            continue
        vistos.add(huella)
        nuevos.append({"asunto": asunto, "descripcion": descripcion, "categoria": categoria})
    return nuevos


def contar(tickets: list[dict], categoria: str) -> int:
    return sum(t["categoria"] == categoria for t in tickets)


def siguiente_id(tickets: list[dict]) -> int:
    return max((int(t["id"].removeprefix("S-")) for t in tickets), default=0) + 1


def asignar_particiones(tickets: list[dict], validacion: float, semilla: int) -> None:
    """Marca cada ticket como de entrenamiento o de validación, en la misma proporción por
    categoría. Solo depende de los IDs y la semilla: si se corre dos veces, da lo mismo."""
    azar = random.Random(semilla)
    for categoria in CATEGORIES:
        ids = sorted(t["id"] for t in tickets if t["categoria"] == categoria)
        azar.shuffle(ids)
        en_validacion = set(ids[: round(len(ids) * validacion)])
        for ticket in tickets:
            if ticket["categoria"] == categoria:
                es_validacion = ticket["id"] in en_validacion
                ticket["particion"] = "validacion" if es_validacion else "entrenamiento"


def claves_de_evaluacion(rutas: tuple[Path, ...] = EVALUACION) -> set[str]:
    """Huellas de los tickets con los que se evalúa: el entrenamiento no puede traerlos."""
    return {clave(t["descripcion"]) for ruta in rutas if ruta.exists() for t in load_jsonl(ruta)}


def guardar(ruta: Path, tickets: list[dict]) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ordenados = sorted(tickets, key=lambda t: t["id"])
    lineas = [json.dumps(t, ensure_ascii=False) for t in ordenados]
    ruta.write_text("".join(f"{linea}\n" for linea in lineas), encoding="utf-8")


def relativa(ruta: Path) -> str:
    try:
        return ruta.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return ruta.as_posix()


# --- Ejecución con el LLM ------------------------------------------------------------


def generar(
    cliente: LLMClient,
    prompt: Prompt,
    tickets: list[dict],
    vistos: set[str],
    *,
    por_categoria: int,
    por_llamada: int,
    azar: random.Random,
    al_avanzar: Callable[[str], None] = lambda categoria: None,
    max_sin_avance: int = 3,
) -> int:
    """Pide tickets al LLM hasta tener `por_categoria` de cada categoría y regresa cuántas
    veces pidió. Agrega los nuevos a `tickets` y llama a `al_avanzar` después de cada lote.

    Si una categoría pasa `max_sin_avance` lotes seguidos sin tickets nuevos, lanza
    `SinProgreso`: el LLM ya solo repite.
    """
    pedidos = 0
    log_extra = {"prompt_name": prompt.name, "prompt_version": prompt.version}
    for categoria in CATEGORIES:
        sin_avance = 0
        while (faltan := por_categoria - contar(tickets, categoria)) > 0:
            mensajes = prompt.render(
                company=COMPANY,
                n=min(por_llamada, faltan),
                categoria=categoria,
                areas=azar.sample(AREAS, 3),
                estilos=azar.sample(ESTILOS, 3),
            )
            lote = generate_structured(
                cliente, mensajes, LoteGenerado, log_extra=log_extra, **prompt.model_params
            )
            pedidos += 1
            nuevos = limpiar(lote.tickets, categoria, vistos, limite=faltan)
            numero = siguiente_id(tickets)
            for ticket in nuevos:
                tickets.append({"id": f"S-{numero:04d}", **ticket})
                numero += 1
            sin_avance = 0 if nuevos else sin_avance + 1
            if sin_avance == max_sin_avance:
                raise SinProgreso(
                    f"{categoria}: {max_sin_avance} lotes seguidos sin tickets nuevos."
                )
            al_avanzar(categoria)
    return pedidos


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Genera tickets etiquetados con el LLM.")
    parser.add_argument("--por-categoria", type=int, default=300)
    parser.add_argument("--por-llamada", type=int, default=25)
    parser.add_argument("--validacion", type=float, default=0.2, help="Fracción para validar.")
    parser.add_argument("--semilla", type=int, default=16)
    parser.add_argument("--salida", type=Path, default=SALIDA)
    parser.add_argument(
        "--provider",
        choices=KNOWN_PROVIDERS,
        help="Proveedor a usar, sin fallback (por defecto PRIMARY del .env).",
    )
    args = parser.parse_args(argv)
    if args.por_categoria < 1 or args.por_llamada < 1:
        parser.error("--por-categoria y --por-llamada van de 1 en adelante.")
    if not 0 <= args.validacion < 1:
        parser.error("--validacion va de 0 a 1, por ejemplo 0.2.")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tickets = load_jsonl(args.salida) if args.salida.exists() else []
    vistos = {clave(t["descripcion"]) for t in tickets} | claves_de_evaluacion()
    faltan = sum(max(args.por_categoria - contar(tickets, c), 0) for c in CATEGORIES)
    llamadas, costo = 0, 0.0

    if faltan:
        try:
            prompt = PromptKit(ROOT / "prompts").get("generador_tickets")
            overrides = {"primary": args.provider} if args.provider else {}
            settings = Settings(fallbacks=[], max_retries=BATCH_MAX_RETRIES, **overrides)
            cliente = LLMClient.from_settings(settings)
        except (PromptNotFoundError, ValueError, NotImplementedError) as e:
            if isinstance(e, ValidationError):
                e = "; ".join(err["msg"].removeprefix("Value error, ") for err in e.errors())
            print(f"Error: {e}", file=sys.stderr)
            return 1

        def al_avanzar(categoria: str) -> None:
            asignar_particiones(tickets, args.validacion, args.semilla)
            guardar(args.salida, tickets)
            hechos = contar(tickets, categoria)
            print(f"{categoria}: {hechos}/{args.por_categoria}", file=sys.stderr)

        # La semilla cambia con lo que ya había: al retomar no se repiten las mismas áreas.
        azar = random.Random(args.semilla + len(tickets))
        with cliente.track() as uso:
            try:
                generar(
                    cliente,
                    prompt,
                    tickets,
                    vistos,
                    por_categoria=args.por_categoria,
                    por_llamada=args.por_llamada,
                    azar=azar,
                    al_avanzar=al_avanzar,
                )
            except (AllProvidersFailedError, StructuredOutputError, SinProgreso) as e:
                print(f"Error: {e}", file=sys.stderr)
                print(
                    f"Quedaron {len(tickets)} tickets en {relativa(args.salida)}. "
                    "Corre el mismo comando para seguir donde se quedó.",
                    file=sys.stderr,
                )
                return 1
        llamadas, costo = uso.calls, uso.cost_usd

    asignar_particiones(tickets, args.validacion, args.semilla)
    guardar(args.salida, tickets)
    validacion = sum(t["particion"] == "validacion" for t in tickets)
    texto_llamadas = "1 llamada" if llamadas == 1 else f"{llamadas} llamadas"
    print(
        f"{relativa(args.salida)}: {len(tickets)} tickets, {len(tickets) - validacion} de "
        f"entrenamiento y {validacion} de validación · {texto_llamadas} · ${costo:.4f}"
    )
    print(" · ".join(f"{c} {contar(tickets, c)}" for c in CATEGORIES))
    return 0


if __name__ == "__main__":
    sys.exit(main())
