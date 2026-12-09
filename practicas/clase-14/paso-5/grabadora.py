"""Grabar y reproducir: las respuestas reales se guardan una vez y los tests las reproducen."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from llm import LLM


class SinGrabacion(LookupError):
    """No hay respuesta grabada para ese prompt."""


def huella(prompt: str) -> str:
    """Identifica un prompt: si cambia una letra, cambia la huella."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]


class LLMGrabado:
    """Reproduce respuestas grabadas. Si recibe un `llm`, graba las que falten."""

    def __init__(self, archivo: Path, llm: LLM | None = None) -> None:
        self.archivo = archivo
        self.llm = llm
        self.grabaciones: dict[str, dict[str, str]] = {}
        if archivo.exists():
            self.grabaciones = json.loads(archivo.read_text(encoding="utf-8"))

    def completar(self, prompt: str) -> str:
        clave = huella(prompt)
        if clave not in self.grabaciones:
            if self.llm is None:
                raise SinGrabacion(
                    f"No hay respuesta grabada para este prompt ({clave}). "
                    f"Grábala con: uv run grabar.py --prompt {self.archivo.stem}"
                )
            respuesta = self.llm.completar(prompt)
            self.grabaciones[clave] = {"prompt": prompt, "respuesta": respuesta}
            self.guardar()
        return self.grabaciones[clave]["respuesta"]

    def guardar(self) -> None:
        self.archivo.parent.mkdir(parents=True, exist_ok=True)
        texto = json.dumps(self.grabaciones, ensure_ascii=False, indent=2, sort_keys=True)
        self.archivo.write_text(texto + "\n", encoding="utf-8")
