"""Los LLM de la práctica. Todos tienen el mismo método: completar(prompt) -> str.

- LLMFalso: no cuesta ni pide llave. Decide con palabras clave y, a veces, cambia la forma
  de la respuesta, como un LLM de verdad.
- LLMReal: Gemini o Groq, con las llaves del .env de la raíz del repo.
- LLMFijo: contesta siempre lo mismo; para los tests.
"""

from __future__ import annotations

import json
import os
import random
from typing import Protocol

import httpx
from dotenv import find_dotenv, load_dotenv


class LLM(Protocol):
    def completar(self, prompt: str) -> str: ...


def extraer_ticket(prompt: str) -> str:
    """El ticket va entre <<< y >>> en el prompt."""
    inicio = prompt.index("<<<") + len("<<<")
    return prompt[inicio : prompt.index(">>>", inicio)].strip()


# Con estas palabras decide el LLM falso. Un LLM de verdad no funciona así: aquí basta con
# algo que conteste parecido, sin costo y sin llave.
CATEGORIAS = {
    "acceso": ["contraseña", "iniciar sesión", "bloqueada", "acceso"],
    "facturación": ["factura", "cobr", "pago", "reembolso", "tarjeta"],
    "falla": ["error", "caído", "lento", "no funciona"],
}
URGENTE = ["urgente", "no puedo trabajar", "todo el equipo", "caído"]
SIN_PRISA = ["cuando puedan", "sugerencia", "duda"]


class LLMFalso:
    """Clasifica con palabras clave. Con probabilidad `ruido`, la respuesta cambia de forma
    (texto alrededor, un bloque de código o mayúsculas sin acentos), pero no de contenido.

    Con `semilla`, repite la misma secuencia de respuestas en cada ejecución.
    """

    def __init__(self, ruido: float = 0.3, semilla: int | None = None) -> None:
        self.ruido = ruido
        self.azar = random.Random(semilla)

    def completar(self, prompt: str) -> str:
        ticket = extraer_ticket(prompt).lower()
        categoria = "otro"
        for nombre, palabras in CATEGORIAS.items():
            if any(palabra in ticket for palabra in palabras):
                categoria = nombre
                break
        prioridad = "media"
        if "Prioridad alta si" in prompt:  # solo si el prompt trae los criterios
            if any(palabra in ticket for palabra in URGENTE):
                prioridad = "alta"
            elif any(palabra in ticket for palabra in SIN_PRISA):
                prioridad = "baja"
        return self._dar_forma(categoria, prioridad)

    def _dar_forma(self, categoria: str, prioridad: str) -> str:
        datos = {"categoria": categoria, "prioridad": prioridad}
        limpia = json.dumps(datos, ensure_ascii=False)
        if self.azar.random() >= self.ruido:
            return limpia
        forma = self.azar.choice(["prosa", "bloque", "mayúsculas"])
        if forma == "prosa":
            return f"Claro. Esta es la clasificación: {limpia}"
        if forma == "bloque":
            return f"```json\n{limpia}\n```"
        sin_acento = categoria.replace("ó", "o").capitalize()
        return json.dumps({"categoria": sin_acento, "prioridad": prioridad.capitalize()})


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
