"""El clasificador de tickets especializado (Clase 16): un modelo chico, fine-tuneado para
esta sola tarea, que corre en tu máquina con onnxruntime. Sin LLM, sin red y sin llave.

El modelo se entrena en Colab con `notebooks/clase16_finetuning_v2.ipynb`, se exporta a ONNX y
se publica en Hugging Face. La primera vez se descarga (unos 270 MB) y queda en el caché de
Hugging Face, en tu carpeta de usuario.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from prompting import CATEGORIES

REPO_POR_DEFECTO = "RamsesCamas/clasificador-tickets-distilbeto"
# Para usar otro modelo: CLASIFICADOR_MODELO=usuario/repo o una carpeta con los archivos.
VARIABLE_MODELO = "CLASIFICADOR_MODELO"
# Lo único que se descarga: el repo también trae los pesos de PyTorch, que aquí no se usan.
ARCHIVOS = ("config.json", "tokenizer.json", "model.onnx", "agente_operador.json")
ENTRADAS_CONOCIDAS = frozenset({"input_ids", "attention_mask", "token_type_ids"})


class ModeloNoDisponible(RuntimeError):
    """No se pudo abrir el modelo: faltan archivos, no se pudo descargar o no le sirve al
    proyecto. Quien abre el modelo atrapa solo esta excepción y muestra su mensaje."""


class EtiquetasDistintas(ModeloNoDisponible):
    """Las salidas del modelo no son las categorías del proyecto. Es un caso de
    `ModeloNoDisponible`: un modelo con otras categorías tampoco se puede usar."""


@dataclass(frozen=True)
class Prediccion:
    categoria: str
    confianza: float  # la probabilidad de la categoría elegida, de 0 a 1
    probabilidades: dict[str, float]
    latencia_ms: float


def softmax(logits: np.ndarray) -> np.ndarray:
    """Convierte los logits del modelo en probabilidades que suman 1."""
    exponenciales = np.exp(logits - logits.max())
    return exponenciales / exponenciales.sum()


def etiquetas_de(config: dict) -> list[str]:
    """Las etiquetas en el orden de las salidas del modelo, según `id2label` de config.json."""
    id2label = config["id2label"]
    return [id2label[str(i)] for i in range(len(id2label))]


def revisar_etiquetas(etiquetas: Sequence[str]) -> None:
    """El contrato con el resto del proyecto: el modelo responde con las mismas categorías
    que `CATEGORIES`, ni una más ni una menos. Si no, falla al abrirlo, no a medio día."""
    faltan = sorted(set(CATEGORIES) - set(etiquetas))
    sobran = sorted(set(etiquetas) - set(CATEGORIES))
    if faltan or sobran or len(etiquetas) != len(CATEGORIES):
        raise EtiquetasDistintas(
            "Las salidas del modelo no son las categorías del proyecto. "
            f"Faltan: {', '.join(faltan) or 'ninguna'}. Sobran: {', '.join(sobran) or 'ninguna'}."
        )


def origen_por_defecto() -> str:
    return os.environ.get(VARIABLE_MODELO) or REPO_POR_DEFECTO


class ClasificadorEspecializado:
    """Clasifica un texto con el modelo ONNX: tokeniza, corre el modelo y elige la categoría
    con más probabilidad.

    `sesion` es una `onnxruntime.InferenceSession` y `tokenizador`, un `tokenizers.Tokenizer`;
    en los tests son objetos falsos con los mismos métodos.
    """

    def __init__(
        self,
        sesion: Any,
        tokenizador: Any,
        etiquetas: Sequence[str],
        *,
        entrada: str = "descripcion",
        origen: str = "",
    ) -> None:
        revisar_etiquetas(etiquetas)
        self.entradas = [e.name for e in sesion.get_inputs()]
        desconocidas = sorted(set(self.entradas) - ENTRADAS_CONOCIDAS)
        if desconocidas:
            raise ModeloNoDisponible(f"El modelo pide entradas desconocidas: {desconocidas}.")
        self.sesion = sesion
        self.tokenizador = tokenizador
        self.etiquetas = list(etiquetas)
        # El campo del ticket con el que se entrenó: hay que darle el mismo al clasificar.
        self.entrada = entrada
        self.origen = origen

    @classmethod
    def desde_carpeta(cls, carpeta: Path, origen: str | None = None) -> ClasificadorEspecializado:
        faltan = [nombre for nombre in ARCHIVOS if not (carpeta / nombre).is_file()]
        if faltan:
            raise ModeloNoDisponible(f"En {carpeta} faltan: {', '.join(faltan)}.")
        import onnxruntime
        from tokenizers import Tokenizer

        config = json.loads((carpeta / "config.json").read_text(encoding="utf-8"))
        ajustes = json.loads((carpeta / "agente_operador.json").read_text(encoding="utf-8"))
        tokenizador = Tokenizer.from_file(str(carpeta / "tokenizer.json"))
        tokenizador.no_padding()  # un ticket a la vez: sin relleno
        tokenizador.enable_truncation(max_length=ajustes["max_tokens"])
        sesion = onnxruntime.InferenceSession(
            str(carpeta / "model.onnx"), providers=["CPUExecutionProvider"]
        )
        return cls(
            sesion,
            tokenizador,
            etiquetas_de(config),
            entrada=ajustes["entrada"],
            origen=origen or str(carpeta),
        )

    @classmethod
    def desde_hub(cls, repo: str, revision: str | None = None) -> ClasificadorEspecializado:
        """Descarga el modelo la primera vez; después lo toma del caché."""
        from huggingface_hub import snapshot_download

        try:
            carpeta = snapshot_download(repo, revision=revision, allow_patterns=list(ARCHIVOS))
        except Exception as e:  # sin red, repo mal escrito o privado
            raise ModeloNoDisponible(f"No se pudo descargar {repo} de Hugging Face. {e}") from e
        return cls.desde_carpeta(Path(carpeta), origen=repo)

    @classmethod
    def abrir(cls, origen: str | None = None) -> ClasificadorEspecializado:
        """Una carpeta con los archivos o un repo de Hugging Face. Sin `origen`, usa la variable
        CLASIFICADOR_MODELO o, si no existe, el modelo de la clase."""
        origen = origen or origen_por_defecto()
        if Path(origen).is_dir():
            return cls.desde_carpeta(Path(origen))
        return cls.desde_hub(origen)

    def clasificar(self, texto: str) -> Prediccion:
        inicio = time.perf_counter()
        codificado = self.tokenizador.encode(texto)
        ids = np.array([codificado.ids], dtype=np.int64)
        valores = {
            "input_ids": ids,
            "attention_mask": np.array([codificado.attention_mask], dtype=np.int64),
            "token_type_ids": np.zeros_like(ids),
        }
        logits = self.sesion.run(None, {nombre: valores[nombre] for nombre in self.entradas})[0]
        probabilidades = softmax(logits[0])
        mejor = int(probabilidades.argmax())
        latencia_ms = (time.perf_counter() - inicio) * 1000
        return Prediccion(
            categoria=self.etiquetas[mejor],
            confianza=float(probabilidades[mejor]),
            probabilidades={
                e: float(p) for e, p in zip(self.etiquetas, probabilidades, strict=True)
            },
            latencia_ms=latencia_ms,
        )
