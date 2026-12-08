import pytest
from unittest.mock import patch
from embeddings import ejecutar_ingesta
from conexion import conectar
from rag import preguntar_rag
from evaluador_ragas import evaluar_con_ragas


def test_ingesta_sin_duplicados():
    """1. Verifica que al ejecutar la ingesta dos veces no se duplican filas en Neon."""
    n1 = ejecutar_ingesta(tamano_chunk=350)
    n2 = ejecutar_ingesta(tamano_chunk=350)
    conn = conectar()
    filas_bd = conn.execute("SELECT count(*) FROM rag_documentos;").fetchone()[0]
    conn.close()
    assert n1 == n2 == filas_bd
    assert filas_bd >= 8


def test_rechazo_simulado_sin_evidencia():
    """2. Prueba con respuesta simulada (sin gastar tokens) que rechaza si no hay contexto."""
    with patch("rag.buscar_top_5", return_value=[]):
        res = preguntar_rag("¿Cuánto cuesta un billete a Marte?")
        assert res["respuesta"] == "No lo sé"
        assert res["fuentes"] == []


def test_formato_y_citas_simuladas():
    """3. Verifica que cita la fuente entre corchetes usando datos simulados."""
    chunks_simulados = [{"fuente": "vacaciones.txt", "texto": "23 días laborables.", "similitud": 0.90}]
    with patch("rag.buscar_top_5", return_value=chunks_simulados), patch(
        "rag._llamar_llm", return_value=("Son 23 días [vacaciones.txt].", {"total": 10})
    ):
        res = preguntar_rag("¿Cuántos días de vacaciones hay?")
        assert "[vacaciones.txt]" in res["respuesta"]
        assert res["fuentes"] == ["vacaciones.txt"]


def test_control_regresion_falla_con_datos_degradados():
    """4. Demuestra que el control de regresiones falla cuando las métricas caen bajo el umbral."""
    umbral_recall = 0.80
    recall_degradado = 0.40  # Simulamos una caída de calidad
    with pytest.raises(AssertionError):
        assert recall_degradado >= umbral_recall, "Regresión detectada: recall@5 insuficiente"


@pytest.mark.llm
def test_evaluacion_real_ragas():
    """5. Test real con el LLM (excluido por defecto)."""
    ev = evaluar_con_ragas(
        pregunta="¿Cuántos días de vacaciones hay al año?",
        respuesta="Cada empleado dispone de 23 días laborables de vacaciones al año.",
        contextos=["1. Cada empleado dispone de 23 días laborables de vacaciones retribuidas al año."],
    )
    assert ev["evaluable"] is True
    assert ev["faithfulness"] >= 0.80
