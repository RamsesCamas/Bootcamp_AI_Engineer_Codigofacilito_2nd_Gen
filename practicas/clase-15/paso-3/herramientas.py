"""Las herramientas del agente y lo que tocan: artículos de ayuda, respuestas y reembolsos."""

from __future__ import annotations

import json
from pathlib import Path

AQUI = Path(__file__).parent

# Un router por reglas, como el de la Clase 9: decide qué artículo acompaña al ticket.
TEMAS = {
    "portal": ["portal", "descarg"],
    "acceso": ["contraseña", "iniciar sesión", "bloqueada", "acceso"],
    "facturación": ["factura", "cobr", "pago", "reembolso", "tarjeta"],
    "falla": ["error", "caído", "lento", "no funciona"],
}


def tema_de(texto: str) -> str:
    texto = texto.lower()
    for tema, palabras in TEMAS.items():
        if any(palabra in texto for palabra in palabras):
            return tema
    return ""


class Sistema:
    """Guarda lo que hacen las herramientas, para saber después qué pasó."""

    def __init__(self) -> None:
        archivo = AQUI / "datos" / "articulos.json"
        self.articulos: dict[str, str] = json.loads(archivo.read_text(encoding="utf-8"))
        self.efectos: list[str] = []

    def consultar_articulo(self, tema: str) -> str:
        return self.articulos.get(tema, "")

    def responder(self, ticket: str, mensaje: str) -> None:
        self.efectos.append(f"responder({ticket})")

    def reembolsar(self, ticket: str, monto: int) -> None:
        self.efectos.append(f"reembolsar({ticket}, {monto})")
