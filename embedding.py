# File Name: embedding.py
# Objetivo: Transformar chunks de texto en embeddings usando Google Gemini y subirlos a Qdrant.

# 1) Lee chunks desde chunks_output.txt (formato producido por tu chunker)
# 2) Genera embeddings usando Google Gemini (text-embedding-004) vía google-genai
# 3) Sube puntos (id, vector, payload) a Qdrant en lotes via HTTP PUT

# Requisitos:
#     pip install google-genai requests tqdm
# Autenticación Google:
#     export GOOGLE_API_KEY="tu_api_key_de_Google"   # (o set en Windows)
# Qdrant:
#     Ten tu Qdrant corriendo y accesible en QDRANT_URL


import os
import re
import time
from typing import List, Any
import requests
from tqdm import tqdm


# ==== CONFIG ====
CHUNKS_FILE = "chunks_output.txt"   # archivo con los chunks (output del chunker)
QDRANT_URL = os.getenv("QDRANT_URL", "")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "Lrtibase")
BATCH_UPLOAD = 64                 # número de puntos por PUT a Qdrant
MODEL_NAME = os.getenv("GEMINI_MODEL", "text-embedding-004")
OUTPUT_DIMENSIONALITY = int(os.getenv("OUTPUT_DIM", "768"))  # default 768 para text-embedding-004
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")  # debe estar exportada
WAIT_FOR_QDRANT = True


# ==== Validaciones iniciales ====
if not GOOGLE_API_KEY:
    raise SystemExit("Debes exportar GOOGLE_API_KEY en tu entorno. (ver instrucciones en el script)")


# ==== Import google-genai dinámico (para dar un error claro si falta) ====
try:
    from google import genai
    from google.genai import types as genai_types
except Exception as e:
    raise SystemExit("Falta la librería google-genai. Instala con: pip install google-genai") from e


# ==== Utility: leer chunks del archivo (robusto) ====
def read_chunks_from_file(path: str) -> List[str]:
    text = open(path, "r", encoding="utf-8").read()
    # Intentamos extraer bloques marcados como [Chunk N]\n...separator
    matches = re.findall(r'\[Chunk\s*\d+\]\s*\n(.*?)(?:\n-+\n|$)', text, flags=re.S)
    if matches:
        chunks = [m.strip() for m in matches if len(m.strip()) > 20]
        return chunks
    # fallback: dividir por línea larga de guiones (como en el script anterior)
    parts = re.split(r'\n-{10,}\n', text)
    parts = [p.strip() for p in parts if len(p.strip()) > 20]
    if parts:
        return parts
    # último recurso: todo el archivo como un chunk
    return [text.strip()]


# ==== Google GenAI client init ====
def init_genai_client(api_key: str):
    # Crea cliente y configura API Key
    client = genai.Client(api_key=api_key)
    return client


# ==== Extraer vector del resultado robustamente ====
def extract_vector_from_result(emb_result: Any):
    if emb_result is None:
        return None

    embeddings = None
    if hasattr(emb_result, "embeddings"):
        embeddings = emb_result.embeddings
    elif isinstance(emb_result, dict) and "embeddings" in emb_result:
        embeddings = emb_result["embeddings"]
    else:
        embeddings = emb_result

    # Tomamos el primer embedding y extraemos su vector
    if isinstance(embeddings, list) and len(embeddings) > 0:
        first = embeddings[0]
        if hasattr(first, "values"):
            return list(first.values)
        if isinstance(first, dict) and "embedding" in first:
            return list(first["embedding"])
        if isinstance(first, dict) and "value" in first:
            return list(first["value"])
        if isinstance(first, list):
            return list(first)
    if isinstance(emb_result, list):
        return list(emb_result)
    return None


# ==== Generar embedding para un texto (usa output_dimensionality y task_type opcional) ====
def generate_embedding(client, text: str, output_dim: int = None, task_type: str = None):
    try:
        result = client.models.embed_content(model=MODEL_NAME, contents=[text])
    except Exception as e:
        # Reintento simple en caso de fallo transitorio
        time.sleep(1)
        result = client.models.embed_content(model=MODEL_NAME, contents=[text])
    vec = extract_vector_from_result(result)
    return vec


# ==== Qdrant helpers ====
def create_qdrant_collection_if_missing(qdrant_url: str, collection: str, vector_size: int):
    url = f"{qdrant_url}/collections/{collection}"
    payload = {
        "vectors": {"size": vector_size, "distance": "Cosine"}
    }
    resp = requests.put(url, json=payload)
    if resp.status_code in (200, 201):
        print(f"Colección Qdrant '{collection}' OK (size={vector_size}).")
    else:
        # si ya existe, Qdrant devuelve 200, si hay error lo mostramos
        print(f"Respuesta creación colección: {resp.status_code} - {resp.text}")


# ==== Subimos a Qdrant ====
def upload_points_to_qdrant(qdrant_url: str, collection: str, points: List[dict], wait: bool = True):
    url = f"{qdrant_url}/collections/{collection}/points"
    params = {"wait": "true"} if wait else {}
    payload = {"points": points}
    resp = requests.put(url, params=params, json=payload)
    if resp.status_code not in (200, 201):
        raise RuntimeError(f"Error al subir a Qdrant: {resp.status_code} - {resp.text}")
    return resp.json()


# ==== MAIN ====
def main():
    print("Leyendo chunks...")
    chunks = read_chunks_from_file(CHUNKS_FILE)
    print(f"{len(chunks)} chunks detectados.")

    # Inicializa cliente Gemini
    client = init_genai_client(GOOGLE_API_KEY)

    # Crea colección Qdrant (si no existe)
    VECTOR_SIZE = OUTPUT_DIMENSIONALITY
    create_qdrant_collection_if_missing(QDRANT_URL, COLLECTION_NAME, VECTOR_SIZE)

    points_batch = []
    total = len(chunks)
    id_counter = 0

    for i, chunk in enumerate(tqdm(chunks, desc="Embeddings -> Qdrant")):
        id_counter += 1
        # Genera embedding (ajusta task_type si quieres 'DOCUMENT' o 'SEMANTIC_SIMILARITY')
        vector = generate_embedding(client, chunk, output_dim=OUTPUT_DIMENSIONALITY, task_type="DOCUMENT")
        if vector is None:
            print(f"No se obtuvo vector para chunk {i+1} - saltando")
            continue

        # Aseguramos la dimensión esperada
        if len(vector) != VECTOR_SIZE:
            print(f"Atención: vector devuelto dimensión {len(vector)} != VECTOR_SIZE {VECTOR_SIZE}")
            # Si el servidor devolvió más dimensiones pero Qdrant espera menos, truncamos (si es intencional)
            if len(vector) > VECTOR_SIZE:
                vector = vector[:VECTOR_SIZE]
            else:
                # no podemos auto-aumentar dimensión; saltar/ajustar COLLECTION_SIZE manualmente
                raise RuntimeError("Dimensión de vector incompatible. Ajusta OUTPUT_DIM o la colección Qdrant.")

        payload = {
            "text": chunk,
            "source": "LRTI",
            "chunk_index": i+1
        }

        points_batch.append({
            "id": id_counter,
            "vector": vector,
            "payload": payload
        })

        # Envia en lotes
        if len(points_batch) >= BATCH_UPLOAD:
            upload_points_to_qdrant(QDRANT_URL, COLLECTION_NAME, points_batch, wait=WAIT_FOR_QDRANT)
            points_batch = []

    # envia lote final si existe
    if points_batch:
        upload_points_to_qdrant(QDRANT_URL, COLLECTION_NAME, points_batch, wait=WAIT_FOR_QDRANT)

    print("Embeddings subidos a Qdrant con éxito.")


if __name__ == "__main__":
    main()
