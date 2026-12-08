import asyncio
import math
import os
from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.metrics.collections import Faithfulness, AnswerRelevancy

load_dotenv()

MODELO_EVAL = os.getenv("EVAL_MODEL") or os.getenv("GEN_MODEL") or os.getenv("MODEL")
MODELO_EMB = os.getenv("EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

# Creamos un único bucle persistente para evitar el RuntimeError en Windows
_loop = asyncio.new_event_loop()
asyncio.set_event_loop(_loop)

_cliente_async = AsyncOpenAI(base_url=os.getenv("BASE_URL"), api_key=os.getenv("OPENROUTER_API_KEY"))
_llm_juez = llm_factory(MODELO_EVAL, client=_cliente_async)
_emb_juez = HuggingFaceEmbeddings(model=MODELO_EMB)

_metrica_faithfulness = Faithfulness(llm=_llm_juez)
_metrica_relevancy = AnswerRelevancy(llm=_llm_juez, embeddings=_emb_juez)


async def _evaluar_async(pregunta: str, respuesta: str, contextos: list[str]) -> dict:
    if not contextos or "no lo sé" in respuesta.lower():
        return {
            "faithfulness": None,
            "answer_relevancy": None,
            "evaluable": False,
            "motivo": "Contexto vacío o abstención ('No lo sé')",
        }

    try:
        res_f = await _metrica_faithfulness.ascore(
            user_input=pregunta,
            response=respuesta,
            retrieved_contexts=contextos,
        )
        res_r = await _metrica_relevancy.ascore(
            user_input=pregunta,
            response=respuesta,
        )

        val_f = float(res_f.value)
        val_r = float(res_r.value)

        if math.isnan(val_f) or math.isnan(val_r):
            return {
                "faithfulness": None,
                "answer_relevancy": None,
                "evaluable": False,
                "motivo": "El juez devolvió NaN",
            }

        return {
            "faithfulness": round(val_f, 3),
            "answer_relevancy": round(val_r, 3),
            "evaluable": True,
            "motivo": "OK",
        }
    except Exception as error:
        print(f"  [Aviso evaluador]: {error}")
        return {
            "faithfulness": None,
            "answer_relevancy": None,
            "evaluable": False,
            "motivo": f"Error evaluador: {error}",
        }


def evaluar_con_ragas(pregunta: str, respuesta: str, contextos: list[str]) -> dict:
    """Usa siempre el mismo bucle persistente sin cerrarlo."""
    return _loop.run_until_complete(_evaluar_async(pregunta, respuesta, contextos))
