from langfuse import get_client
from embeddings import ejecutar_ingesta
from rag import preguntar_rag
from evaluador_ragas import evaluar_con_ragas
from data.preguntas_test import test_preguntas

langfuse = get_client()


def medir_recuperacion(top_5: list[dict], docs_esperados: list[str]) -> tuple[float, float]:
    """Calcula precision@5 y recall@5 por documento único (sin contar dos chunks del mismo archivo)."""
    docs_unicos_recuperados = list(dict.fromkeys([c["fuente"] for c in top_5]))
    relevantes = set(docs_esperados)
    aciertos = len([d for d in docs_unicos_recuperados if d in relevantes])

    # Denominador precision@5 = 5 (los 5 huecos del Top-5)
    precision_5 = aciertos / 5.0
    # Denominador recall@5 = total de documentos relevantes de referencia
    recall_5 = aciertos / len(relevantes)
    return precision_5, recall_5


def evaluar_configuracion(nombre_exp: str, tamano_chunk: int) -> dict:
    print(f"\n>>> Reconstruyendo índice desde cero ({nombre_exp} | chunk={tamano_chunk})...")
    ejecutar_ingesta(tamano_chunk=tamano_chunk)

    p5_lista, r5_lista = [], []
    faith_lista, rel_lista = [], []
    rechazos_ok, abstenciones_mal, no_evaluables = 0, 0, 0
    total_resp, total_sin_resp = 0, 0

    for item in test_preguntas:
        res = preguntar_rag(item["pregunta"], nombre_prueba=nombre_exp)
        es_rechazo = "no lo sé" in res["respuesta"].lower()

        if item["respondible"]:
            total_resp += 1
            p5, r5 = medir_recuperacion(res["top_5"], item["docs"])
            p5_lista.append(p5)
            r5_lista.append(r5)

            if es_rechazo:
                abstenciones_mal += 1

            ev = evaluar_con_ragas(item["pregunta"], res["respuesta"], res["contextos_usados"])
            if ev["evaluable"]:
                faith_lista.append(ev["faithfulness"])
                rel_lista.append(ev["answer_relevancy"])
                if res["trace_id"]:
                    langfuse.create_score(trace_id=res["trace_id"], name="faithfulness", value=ev["faithfulness"])
                    langfuse.create_score(trace_id=res["trace_id"], name="answer_relevancy", value=ev["answer_relevancy"])
            else:
                no_evaluables += 1
        else:
            total_sin_resp += 1
            if es_rechazo:
                rechazos_ok += 1

    langfuse.flush()
    cobertura = len(faith_lista) / total_resp if total_resp else 0.0

    return {
        "Configuración": nombre_exp,
        "Precision@5": round(sum(p5_lista) / len(p5_lista), 3),
        "Recall@5": round(sum(r5_lista) / len(r5_lista), 3),
        "Rechazo correcto": f"{rechazos_ok}/{total_sin_resp} ({rechazos_ok/total_sin_resp:.0%})",
        "Abstenciones mal": abstenciones_mal,
        "Faithfulness": round(sum(faith_lista) / len(faith_lista), 3) if faith_lista else 0.0,
        "AnswerRelevancy": round(sum(rel_lista) / len(rel_lista), 3) if rel_lista else 0.0,
        "Cobertura Ragas": f"{len(faith_lista)}/{total_resp} ({cobertura:.0%}) | No eval: {no_evaluables}",
    }


if __name__ == "__main__":
    res_a = evaluar_configuracion("Config_A_Chunk350", tamano_chunk=350)
    res_b = evaluar_configuracion("Config_B_Chunk150", tamano_chunk=150)

    print("\n" + "=" * 95)
    print("TABLA COMPARATIVA FINAL (SESIÓN 19)")
    print("=" * 95)
    for r in (res_a, res_b):
        for k, v in r.items():
            print(f"  {k:<18}: {v}")
        print("-" * 95)
