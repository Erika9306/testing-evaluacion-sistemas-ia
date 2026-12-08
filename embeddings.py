from pathlib import Path
from pypdf import PdfReader
from conexion import MODELO, conectar, embedding

def leer_documentos(carpeta: str = "documents") -> list[tuple[str, str]]:
    ruta_docs = Path(__file__).parent / carpeta
    documentos = []
    for archivo in sorted(ruta_docs.iterdir()):
        texto = ""
        if archivo.suffix.lower() == ".txt":
            texto = archivo.read_text(encoding="utf-8")
        elif archivo.suffix.lower() == ".pdf":
            lector = PdfReader(archivo)
            texto = "\n".join([pagina.extract_text() or "" for pagina in lector.pages])
        if texto.strip():
            documentos.append((archivo.name, texto))
    return documentos

def trocear(texto: str, tamano: int = 350, solapamiento: int = 50) -> list[str]:
    chunks = []
    inicio = 0
    while inicio < len(texto):
        fin = inicio + tamano
        fragmento = texto[inicio:fin].strip()
        if fragmento:
            chunks.append(fragmento)
        inicio += tamano - solapamiento
    return chunks

def ejecutar_ingesta(tamano_chunk: int = 350, solapamiento: int = 50) -> int:
    conn = conectar()
    with conn.transaction():
        conn.execute("TRUNCATE rag_documentos RESTART IDENTITY;")
        docs = leer_documentos("documents")
        total = 0
        for nombre_archivo, contenido in docs:
            # Quitamos duplicados exactos si los hubiera
            fragmentos = list(dict.fromkeys(trocear(contenido, tamano_chunk, solapamiento)))
            vectores = embedding(fragmentos)
            for frag, emb in zip(fragmentos, vectores):
                conn.execute(
                    "INSERT INTO rag_documentos (fuente, texto, embedding) VALUES (%s, %s, %s);",
                    (nombre_archivo, frag, emb),
                )
            total += len(fragmentos)
    conn.close()
    return total

if __name__ == "__main__":
    total = ejecutar_ingesta(tamano_chunk=350)
    print(f"Listo ({MODELO}): {total} fragmentos guardados en Neon.")
