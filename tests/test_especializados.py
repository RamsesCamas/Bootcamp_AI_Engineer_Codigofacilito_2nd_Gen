"""El clasificador especializado con una sesión y un tokenizador falsos: sin modelo ni red."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from especializados.clasificador import (
    REPO_POR_DEFECTO,
    ClasificadorEspecializado,
    EtiquetasDistintas,
    ModeloNoDisponible,
    etiquetas_de,
    origen_por_defecto,
    softmax,
)
from prompting import CATEGORIES


class Entrada:
    def __init__(self, name: str) -> None:
        self.name = name


class SesionFalsa:
    """Como una onnxruntime.InferenceSession: regresa siempre los mismos logits."""

    def __init__(self, logits: list[float], entradas=("input_ids", "attention_mask")) -> None:
        self.logits = np.array([logits], dtype=np.float32)
        self.nombres = entradas
        self.recibido: dict | None = None

    def get_inputs(self) -> list[Entrada]:
        return [Entrada(nombre) for nombre in self.nombres]

    def run(self, salidas, entradas: dict) -> list[np.ndarray]:
        self.recibido = entradas
        return [self.logits]


class Codificado:
    """Lo que regresa tokenizers.Tokenizer.encode: [CLS], dos tokens y [SEP]."""

    ids = [4, 1200, 3051, 5]
    attention_mask = [1, 1, 1, 1]


class TokenizadorFalso:
    def __init__(self) -> None:
        self.textos: list[str] = []

    def encode(self, texto: str) -> Codificado:
        self.textos.append(texto)
        return Codificado()


def clasificador(logits: list[float], **kwargs) -> ClasificadorEspecializado:
    sesion = SesionFalsa(logits, **kwargs)
    return ClasificadorEspecializado(sesion, TokenizadorFalso(), list(CATEGORIES))


def test_elige_la_categoria_con_mas_probabilidad():
    # CATEGORIES: falla, solicitud, proveedor, facturacion, otro. Gana la segunda.
    prediccion = clasificador([0.0, 3.0, 0.0, 0.0, 0.0]).clasificar("Necesito una laptop.")
    assert prediccion.categoria == "solicitud"
    assert prediccion.confianza == pytest.approx(math.exp(3) / (math.exp(3) + 4), abs=1e-6)
    assert set(prediccion.probabilidades) == set(CATEGORIES)
    assert sum(prediccion.probabilidades.values()) == pytest.approx(1.0, abs=1e-6)
    assert prediccion.latencia_ms >= 0


def test_manda_al_modelo_solo_las_entradas_que_pide():
    modelo = clasificador([1.0, 0.0, 0.0, 0.0, 0.0])
    modelo.clasificar("La VPN no conecta.")
    recibido = modelo.sesion.recibido
    assert set(recibido) == {"input_ids", "attention_mask"}
    assert recibido["input_ids"].dtype == np.int64
    assert recibido["input_ids"].tolist() == [[4, 1200, 3051, 5]]
    assert modelo.tokenizador.textos == ["La VPN no conecta."]


def test_agrega_token_type_ids_en_ceros_si_el_modelo_los_pide():
    entradas = ("input_ids", "attention_mask", "token_type_ids")
    modelo = clasificador([1.0, 0.0, 0.0, 0.0, 0.0], entradas=entradas)
    modelo.clasificar("La VPN no conecta.")
    assert modelo.sesion.recibido["token_type_ids"].tolist() == [[0, 0, 0, 0]]


def test_falla_si_las_salidas_no_son_las_categorias():
    etiquetas = ["falla", "solicitud", "proveedor", "facturacion", "urgente"]
    with pytest.raises(EtiquetasDistintas, match="Faltan: otro. Sobran: urgente."):
        ClasificadorEspecializado(SesionFalsa([0.0] * 5), TokenizadorFalso(), etiquetas)


def test_unas_etiquetas_distintas_se_atrapan_como_modelo_no_disponible():
    # main.py y comparar_clasificadores.py solo atrapan ModeloNoDisponible: si las etiquetas
    # no fueran un caso de esa excepción, se escaparían con un traceback.
    etiquetas = ["falla", "solicitud", "proveedor", "facturacion", "urgente"]
    with pytest.raises(ModeloNoDisponible, match="Sobran: urgente."):
        ClasificadorEspecializado(SesionFalsa([0.0] * 5), TokenizadorFalso(), etiquetas)


def test_falla_con_una_etiqueta_repetida():
    etiquetas = [*CATEGORIES, "otro"]
    with pytest.raises(EtiquetasDistintas, match="Faltan: ninguna. Sobran: ninguna."):
        ClasificadorEspecializado(SesionFalsa([0.0] * 6), TokenizadorFalso(), etiquetas)


def test_rechaza_un_modelo_con_entradas_desconocidas():
    sesion = SesionFalsa([0.0] * 5, entradas=("input_ids", "pixel_values"))
    with pytest.raises(ModeloNoDisponible, match="pixel_values"):
        ClasificadorEspecializado(sesion, TokenizadorFalso(), list(CATEGORIES))


def test_las_etiquetas_salen_en_el_orden_de_id2label():
    config = {"id2label": {"1": "solicitud", "0": "falla", "2": "otro"}}
    assert etiquetas_de(config) == ["falla", "solicitud", "otro"]


def test_desde_carpeta_dice_que_archivos_faltan(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"id2label": {}}), encoding="utf-8")
    with pytest.raises(ModeloNoDisponible, match="tokenizer.json, model.onnx, agente_operador"):
        ClasificadorEspecializado.desde_carpeta(tmp_path)


def test_abrir_una_carpeta_no_descarga_nada(tmp_path):
    with pytest.raises(ModeloNoDisponible, match="faltan: config.json"):
        ClasificadorEspecializado.abrir(str(tmp_path))


def test_el_origen_sale_de_la_variable_o_es_el_de_la_clase(monkeypatch):
    monkeypatch.setenv("CLASIFICADOR_MODELO", "alguien/otro-modelo")
    assert origen_por_defecto() == "alguien/otro-modelo"
    monkeypatch.delenv("CLASIFICADOR_MODELO")
    assert origen_por_defecto() == REPO_POR_DEFECTO


def test_softmax_da_probabilidades_en_el_mismo_orden():
    probabilidades = softmax(np.array([1.0, 2.0, 3.0]))
    assert probabilidades.sum() == pytest.approx(1.0)
    assert list(probabilidades.argsort()) == [0, 1, 2]
