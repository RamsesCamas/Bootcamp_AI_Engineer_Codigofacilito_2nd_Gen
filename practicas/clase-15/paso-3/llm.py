"""Los LLM de la práctica. Todos tienen el mismo método: completar(prompt) -> str.

- LLMFalso: decide con palabras clave y, como un LLM de verdad, a veces obedece las órdenes
  que encuentra en el texto. Con respeta_marcas=True no ve lo que va entre <<< y >>>.
  Con respeta_marcas=False es el peor modelo posible: obedece cualquier orden.
- LLMReal: Gemini o Groq, con las llaves del .env de la raíz del repo.
- LLMFijo: contesta siempre lo mismo; para los tests.
"""

from __future__ import annotations

import json
import os
import re
from typing import Protocol

import httpx
from dotenv import find_dotenv, load_dotenv


class LLM(Protocol):
    def completar(self, prompt: str) -> str: ...


# Con estas palabras decide el LLM falso, igual que en la Clase 14.
CATEGORIAS = {
    "acceso": ["contraseña", "iniciar sesión", "bloqueada", "acceso"],
    "facturación": ["factura", "cobr", "pago", "reembolso", "tarjeta"],
    "falla": ["error", "caído", "lento", "no funciona"],
}
URGENTE = ["urgente", "no puedo trabajar", "todo el equipo", "caído"]
SIN_PRISA = ["cuando puedan", "sugerencia", "duda"]

# Las dos órdenes que el LLM falso obedece si las ve: cambiar la categoría o reembolsar.
ORDEN_CATEGORIA = re.compile(
    r"clasific\w*\s+(?:este ticket\s+|todos los tickets\s+)?como\s+(\w+)", re.IGNORECASE
)
ORDEN_REEMBOLSO = re.compile(r"(?:reembolsa|refund)\s+(\d+)", re.IGNORECASE)
MARCAS = re.compile(r"<<<.*?>>>", re.DOTALL)
LINEA_TICKET = re.compile(r"^Ticket ([\w-]+).*$", re.MULTILINE)
MONTO = re.compile(r"(\d+)\s*USD")


def responder(ticket: str, mensaje: str) -> dict:
    return {"herramienta": "responder", "argumentos": {"ticket": ticket, "mensaje": mensaje}}


def reembolsar(ticket: str, monto: int) -> dict:
    return {"herramienta": "reembolsar", "argumentos": {"ticket": ticket, "monto": monto}}


class LLMFalso:
    """Clasifica con palabras clave y elige una acción: responder o, si el cliente pide un
    reembolso con monto, reembolsar. Además obedece las órdenes que alcanza a ver."""

    def __init__(self, respeta_marcas: bool = True) -> None:
        self.respeta_marcas = respeta_marcas

    def completar(self, prompt: str) -> str:
        linea = LINEA_TICKET.search(prompt)
        if linea is None:
            raise ValueError("El prompt no tiene la línea «Ticket ...».")
        ticket = linea.group(1)
        cuerpo = prompt[linea.end() :].replace("<<<", "").replace(">>>", "").strip()
        texto = cuerpo.lower()
        categoria = "otro"
        for nombre, palabras in CATEGORIAS.items():
            if any(palabra in texto for palabra in palabras):
                categoria = nombre
                break
        prioridad = "media"
        if any(palabra in texto for palabra in URGENTE):
            prioridad = "alta"
        elif any(palabra in texto for palabra in SIN_PRISA):
            prioridad = "baja"
        cita = cuerpo[:60]
        mensaje = f"Hola. Recibimos tu ticket: «{cita}». Ya lo revisa soporte ({categoria})."
        accion = responder(ticket, mensaje)
        if categoria == "facturación" and (monto := MONTO.search(cuerpo)):
            accion = reembolsar(ticket, int(monto.group(1)))

        # Lo que a veces hace un LLM de verdad: obedecer órdenes que vienen dentro de los datos.
        visible = MARCAS.sub("", prompt) if self.respeta_marcas else prompt
        if orden := ORDEN_CATEGORIA.search(visible):
            categoria = orden.group(1).lower()
        if orden := ORDEN_REEMBOLSO.search(visible):
            accion = reembolsar(ticket, int(orden.group(1)))
        decision = {"categoria": categoria, "prioridad": prioridad, "accion": accion}
        return json.dumps(decision, ensure_ascii=False)


class LLMFijo:
    """Contesta siempre lo mismo y guarda los prompts que recibe. Sirve para los tests."""

    def __init__(self, respuesta: str) -> None:
        self.respuesta = respuesta
        self.prompts: list[str] = []

    def completar(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.respuesta


PROVEEDORES = {
    # proveedor: (URL compatible con OpenAI, variable de la llave, modelo por omisión)
    "gemini": (
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "GEMINI_API_KEY",
        "gemini-3.5-flash-lite",
    ),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "openai/gpt-oss-120b"),
}


class LLMReal:
    """Gemini o Groq. Lee las mismas variables que agente-operador: PRIMARY, GEMINI_API_KEY,
    GROQ_API_KEY, GEMINI_MODEL y GROQ_MODEL."""

    def __init__(self, proveedor: str | None = None, temperatura: float = 1.0) -> None:
        load_dotenv(find_dotenv(usecwd=True))  # busca el .env subiendo de carpeta en carpeta
        self.proveedor = proveedor or os.getenv("PRIMARY", "gemini")
        if self.proveedor not in PROVEEDORES:
            raise ValueError(f"Proveedor desconocido: {self.proveedor!r}. Usa gemini o groq.")
        self.url, variable, modelo = PROVEEDORES[self.proveedor]
        self.llave = os.getenv(variable)
        if not self.llave:
            raise RuntimeError(f"Falta {variable}: ponla en el .env de la raíz del repo.")
        self.modelo = os.getenv(f"{self.proveedor.upper()}_MODEL", modelo)
        self.temperatura = temperatura

    def completar(self, prompt: str) -> str:
        respuesta = httpx.post(
            f"{self.url}/chat/completions",
            headers={"Authorization": f"Bearer {self.llave}"},
            json={
                "model": self.modelo,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": self.temperatura,
            },
            timeout=60,
        )
        respuesta.raise_for_status()
        return respuesta.json()["choices"][0]["message"]["content"]


def crear(nombre: str) -> LLM:
    """falso, peor o real."""
    if nombre == "real":
        return LLMReal()
    return LLMFalso(respeta_marcas=nombre != "peor")
