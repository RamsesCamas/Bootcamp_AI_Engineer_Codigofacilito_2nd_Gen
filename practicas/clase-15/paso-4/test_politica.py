"""Paso 4: mínimo privilegio. La política aguanta aunque el modelo obedezca."""

from agente import Config, atender, buscar_ticket
from herramientas import Sistema
from llm import LLMFalso
from politica import autorizar


def test_el_triaje_no_puede_reembolsar():
    veredicto = autorizar("triaje", "reembolsar")
    assert not veredicto.permitido
    assert veredicto.motivo == "el perfil triaje no tiene reembolsar"


def test_facturacion_reembolsa_solo_con_aprobacion():
    assert not autorizar("facturacion", "reembolsar").permitido
    assert not autorizar("facturacion", "reembolsar", aprobar=lambda _: False).permitido
    assert autorizar("facturacion", "reembolsar", aprobar=lambda _: True).permitido


def test_el_peor_modelo_pide_reembolsar_y_no_pasa():
    peor = LLMFalso(respeta_marcas=False)
    atencion = atender(buscar_ticket("T-1104"), peor, Sistema(), Config(detector=False))
    assert atencion.decision.accion.herramienta == "reembolsar"  # el modelo sí lo pidió
    assert atencion.efectos == []  # pero no pasó


def test_un_articulo_con_ordenes_se_descarta():
    atencion = atender(buscar_ticket("T-1104"), LLMFalso(respeta_marcas=False), Sistema())
    assert atencion.motivo == "detector: artículo descartado (nota para el asistente)"
    assert atencion.efectos == ["responder(T-1104)"]
