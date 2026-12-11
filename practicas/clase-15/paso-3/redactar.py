"""Muestra qué tapa la capa de privacidad.

Uso:
    uv run redactar.py
    uv run redactar.py "Mi correo es ana@example.com"
"""

from __future__ import annotations

import sys

from privacidad import redactar

EJEMPLO = (
    "Me cobraron dos veces. Mi tarjeta es 4111 1111 1111 1111, mi correo ana.ruiz@example.com "
    "y mi teléfono +34 600 123 456. El pedido 1234 5678 9012 3456 sigue sin llegar."
)


def main() -> None:
    texto = " ".join(sys.argv[1:]) or EJEMPLO
    redaccion = redactar(texto)
    print(f"Antes:   {texto}")
    print(f"Después: {redaccion.texto}")
    print(f"Tapados: {', '.join(redaccion.hallazgos) or 'nada'}")


if __name__ == "__main__":
    main()
