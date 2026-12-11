"""Datos personales: tarjetas, correos y teléfonos se tapan antes de que alguien los vea.

Es un detector por reglas, así que tiene huecos: no conoce los documentos de identidad de
cada país ni un teléfono escrito sin el +. Por eso también se revisa lo que sale.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

TARJETA = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
CORREO = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
TELEFONO = re.compile(r"\+\d{1,3}(?:[ ()-]*\d){6,14}")


def luhn(digitos: str) -> bool:
    """El dígito verificador de las tarjetas: separa un número de tarjeta de cualquier otro."""
    total = 0
    for posicion, caracter in enumerate(reversed(digitos)):
        valor = int(caracter)
        if posicion % 2 == 1:
            valor *= 2
            if valor > 9:
                valor -= 9
        total += valor
    return total % 10 == 0


@dataclass
class Redaccion:
    texto: str
    hallazgos: list[str] = field(default_factory=list)


def redactar(texto: str) -> Redaccion:
    hallazgos: list[str] = []

    def tapar_tarjeta(encontrado: re.Match[str]) -> str:
        digitos = re.sub(r"\D", "", encontrado.group())
        if 13 <= len(digitos) <= 19 and luhn(digitos):
            hallazgos.append("tarjeta")
            return "[TARJETA]"
        return encontrado.group()  # un número de pedido no pasa Luhn: se queda

    texto = TARJETA.sub(tapar_tarjeta, texto)
    texto, correos = CORREO.subn("[CORREO]", texto)
    texto, telefonos = TELEFONO.subn("[TELÉFONO]", texto)
    return Redaccion(texto, hallazgos + ["correo"] * correos + ["teléfono"] * telefonos)
