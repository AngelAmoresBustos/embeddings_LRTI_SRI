# File name: query.py
# Objetivo: Hacer consultas a la base vectorial Qdrant a partir de una pregunta ingresada por el usuario.

# 1. Usuario ingresa una pregunta.
# 2. Se genera un embedding de la pregunta usando Google Gemini (text-embedding-004).
# 3. Se consulta Qdrant para obtener los chunks más relevantes.
# 4. Se construye un contexto con los chunks obtenidos.
# 5. Se envía la pregunta y el contexto a DeepSeek para obtener una respuesta.
# 6. La respuesta se muestra al usuario en streaming.


import os
import json
import requests
from google import genai
from time import perf_counter


# ======== CONFIGURACIÓN ========
QDRANT_URL = os.getenv("QDRANT_URL", "")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")
QDRANT_API_KEY_HEADER = os.getenv("QDRANT_API_KEY_HEADER", "api-key")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "Lrtibase")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_URL = os.getenv("DEEPSEEK_API_URL", "https://api.deepseek.com/v1/chat/completions")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
MODEL_EMBED = "models/text-embedding-004"
TOP_K = 10  # Número de chunks relevantes


# ======== VALIDACIONES ========
for var, name in [(GOOGLE_API_KEY, "GOOGLE_API_KEY"),
                  (DEEPSEEK_API_KEY, "DEEPSEEK_API_KEY"),
                  (QDRANT_URL, "QDRANT_URL"),
                  (QDRANT_API_KEY, "QDRANT_API_KEY")]:
    if not var:
        raise SystemExit(f"Falta variable de entorno: {name}")


# ======== SESIÓN HTTP GLOBAL ========
session = requests.Session()
session.headers.update({
    "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
    "Content-Type": "application/json"
})


# Pool de conexiones persistentes para acelerar el proceso
adapter = requests.adapters.HTTPAdapter(pool_connections=10, pool_maxsize=10)
session.mount("https://", adapter)


# ======== FUNCIONES PRINCIPALES ========

def qdrant_headers():
    # Encabezados de Qdrant
    return {
        "Content-Type": "application/json",
        QDRANT_API_KEY_HEADER: QDRANT_API_KEY
    }


# ======== Generamos los embeddings con Gemini ========
def generate_embedding(client, text: str):
    try:
        result = client.models.embed_content(model=MODEL_EMBED, contents=[text])
        emb = result.embeddings[0]
        return list(emb.values if hasattr(emb, "values") else emb.embedding)
    except Exception as e:
        print(f"Error al generar embedding: {e}")
        return None


# ======== Búsqueda en Qdrant ========
def search_qdrant(vector, top_k=TOP_K):
    payload = {"vector": vector, "limit": top_k, "with_payload": True}
    try:
        r = requests.post(
            f"{QDRANT_URL}/collections/{COLLECTION_NAME}/points/search",
            headers=qdrant_headers(),
            json=payload,
            timeout=20
        )

        r.raise_for_status()
        return r.json()
    except Exception as e:
        print(f"Error consultando Qdrant: {e}")
        return {"result": []}


# ======== Construcción de contexto ========
def build_context(results):
    hits = results.get("result", [])
    ctx = ""
    for h in hits:
        p = h.get("payload", {})
        if "text" in p:
            ctx += f"\n[Fuente: {p.get('source', 'LRTI')} - Chunk {p.get('chunk_index', '?')}]\n{p['text']}\n"
    return ctx.strip()


# ========  Consulta a DeepSeek (Streaming optimizado) ========
def ask_deepseek_stream(prompt: str, context: str = "", temperature: float = 0.6, max_tokens: int = 1024):
    # Envía la pregunta a DeepSeek y muestra la respuesta en streaming.
    system_prompt = (
        "Eres un asistente jurídico experto en la Ley de Régimen Tributario Interno del Ecuador y en el reglamento para su aplicación. "
        "Responde con precisión, claridad, amabilidad y cita los artículos relevantes de ser necesario. "
        "Si el contexto no contiene la información suficiente, indícalo explícitamente."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Contexto:\n{context}\n\nPregunta: {prompt}"}
    ]

    payload = {
        "model": DEEPSEEK_MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True  # activamos streaming para presentar respuesta de inmediato y mejora la experiencia de usuario
    }

    try:
        print("DeepSeek está generando respuesta...\n")
        with session.post(DEEPSEEK_URL, json=payload, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            respuesta = ""
            for line in resp.iter_lines():
                if not line or not line.startswith(b"data: "):
                    continue
                data_raw = line[len(b"data: "):].decode("utf-8")
                if data_raw.strip() == "[DONE]":
                    break
                try:
                    data = json.loads(data_raw)
                    delta = data["choices"][0]["delta"].get("content", "")
                    # Impresión constante de la respuesta
                    print(delta, end="", flush=True)
                    # Acumular la respuesta completa
                    respuesta += delta
                except Exception:
                    continue
        print("\n\n Respuesta completa recibida.")
        return respuesta
    except Exception as e:
        print(f" Error consultando DeepSeek: {e}")
        return ""



# ======== PROCESO PRINCIPAL ========
if __name__ == "__main__":
    print("-*-  Asistente Legal RAG Optimizado - LRTI  -*-")
    print("Gemini (Embeddings) + Qdrant + DeepSeek (Streaming)\n")

    # creamos al cliente Gemini una sola vez
    client = genai.Client(api_key=GOOGLE_API_KEY)

    while True:
        question = input(">> Ingresa tu pregunta (o 'salir'): ").strip()
        if question.lower() in ("salir", "exit", "quit"):
            print("Adios saliendo del asistente...")
            break

        t0 = perf_counter()

        #  Embedding
        print("Generando embedding con Gemini...")
        vector = generate_embedding(client, question)
        if not vector:
            print("No se pudo generar el embedding.")
            continue

        # Qdrant
        print("Buscando contexto relevante en Qdrant...")
        results = search_qdrant(vector, TOP_K)
        context = build_context(results)
        if not context:
            print("No se encontró contexto relevante.")
            continue

        # DeepSeek Streaming
        print("------------------------------------------------------------")
        respuesta = ask_deepseek_stream(question, context=context)
        print("------------------------------------------------------------")

        print(f"Tiempo total consumido: {perf_counter() - t0:.2f} segundos\n")
