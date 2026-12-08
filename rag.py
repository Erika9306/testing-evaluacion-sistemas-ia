import os
import time
from dotenv import load_dotenv
from openai import OpenAI
from langfuse import observe, get_client
from conexion import conectar, embedding

load_dotenv()

# Leemos los modelos y sus versiones desde .env
MODELO_GEN = os.getenv("GEN_MODEL") or os.getenv("MODEL")
VERSION_GEN = os.getenv("GEN_MODEL_VERSION", "v1.0")
MODELO_EMB = os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
VERSION_EMB = os.getenv("EMBEDDING_VERSION", "v1.0")

# Conectamos con OpenRouter y Langfuse v3
client = OpenAI(base_url=os.getenv("BASE_URL"), api_key=os.getenv("OPENROUTER_API_KEY"))
langfuse = get_client()


def buscar_top_5(pregunta: str, k: int = 5) -> list[dict]:
    """Busca los 5 fragmentos más parecidos en Neon."""
    vector_pregunta = embedding(pregunta)
    conn = conectar()
    filas = conn.execute(
        """
        SELECT fuente, texto, 1 - (embedding <=> %s) AS similitud
        FROM rag_documentos
        ORDER BY embedding <=> %s
        LIMIT %s;
        """,
        (vector_pregunta, vector_pregunta, k),
    ).fetchall()
    conn.close()

    return [
        {"fuente": f[0], "texto": f[1], "similitud": float(f[2])}
        for f in filas
    ]


@observe(as_type="generation", name="respuesta_llm")
def _llamar_llm(pregunta: str, contexto: str) -> tuple[str, dict]:
    """Llama al modelo generador y registra modelo, latencia y tokens oficiales en Langfuse."""
    res = client.chat.completions.create(
        model=MODELO_GEN,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "Responde usando ÚNICAMENTE la información del CONTEXTO. "
                    "Si la respuesta no está en el contexto, responde exactamente: 'No lo sé'. "
                    "Si respondes, cita la fuente entre corchetes al final."
                ),
            },
            {"role": "user", "content": f"CONTEXTO:\n{contexto}\n\nPREGUNTA: {pregunta}"},
        ],
    )
    respuesta = res.choices[0].message.content.strip()
    tokens = {
        "input": res.usage.prompt_tokens if res.usage else 0,
        "output": res.usage.completion_tokens if res.usage else 0,
        "total": res.usage.total_tokens if res.usage else 0,
    }
    # Quitamos 'openai/' para que Langfuse reconozca el modelo y calcule el coste automáticamente
    modelo_limpio = MODELO_GEN.split("/")[-1] if MODELO_GEN else "gpt-4o-mini"

    langfuse.update_current_generation(
        model=modelo_limpio,
        output=respuesta,
        usage_details=tokens,
    )
    return respuesta, tokens


@observe(name="consulta_rag")
def preguntar_rag(pregunta: str, umbral: float = 0.35, nombre_prueba: str = "rag_base") -> dict:
    """Ejecuta el RAG completo y guarda la traza con metadatos en Langfuse."""
    inicio = time.time()

    # 1. Recuperación en Neon (Top-5)
    top_5 = buscar_top_5(pregunta, k=5)
    validos = [c for c in top_5 if c["similitud"] >= umbral]

    # 2. Generación (o rechazo si no hay evidencia)
    if not validos:
        respuesta = "No lo sé"
        fuentes = []
        tokens = {"input": 0, "output": 0, "total": 0}
    else:
        contexto = "\n\n".join([f"[{c['fuente']}]: {c['texto']}" for c in validos])
        respuesta, tokens = _llamar_llm(pregunta, contexto)
        fuentes = list(dict.fromkeys([c["fuente"] for c in validos]))

    latencia_ms = round((time.time() - inicio) * 1000, 1)

    langfuse.update_current_span(
        output={"respuesta": respuesta, "fuentes": fuentes},
        metadata={
            "experimento": nombre_prueba,
            "modelo_generacion": MODELO_GEN,
            "version_generacion": VERSION_GEN,
            "modelo_embeddings": MODELO_EMB,
            "version_embeddings": VERSION_EMB,
            "latencia_ms": latencia_ms,
        },
    )

    trace_id = langfuse.get_current_trace_id()
    langfuse.flush()

    return {
        "pregunta": pregunta,
        "respuesta": respuesta,
        "fuentes": fuentes,
        "top_5": top_5,
        "contextos_usados": [c["texto"] for c in validos],
        "latencia_ms": latencia_ms,
        "tokens": tokens,
        "trace_id": trace_id,
    }


if __name__ == "__main__":
    for q in ["¿Cuántos días de vacaciones hay al año?", "¿Cuánto cobra un programador junior?"]:
        r = preguntar_rag(q)
        print(f"\nP: {r['pregunta']}")
        print(f"R: {r['respuesta']} | Fuentes: {r['fuentes']} | Tiempo: {r['latencia_ms']} ms")
