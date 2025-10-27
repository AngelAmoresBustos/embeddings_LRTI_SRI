# File name: pdf2txt.py
# Objetivo: Extraer texto de un PDF, limpiarlo y dividirlo en chunks para su posterior procesamiento.

# 1. Abre un archivo PDF
# 2. Extrae el texto de cada página
# 3. Limpia el texto eliminando saltos de línea y espacios innecesarios   
# 4. Divide el texto en chunks de tamaño manejable, con solapamiento entre ellos
# 5. Guarda los chunks en un archivo de texto para su posterior uso

import re
from PyPDF2 import PdfReader


# ===== CONFIGURACIÓN =====
PDF_PATH = "sri_lrti/001-LEY DE REGIMEN TRIBUTARIO INTERNO, LRTI.pdf"
CHUNK_SIZE = 2000      # tamaño del chunk en caracteres
CHUNK_OVERLAP = 500    # solapamiento en caracteres
USE_ARTICLE_SEPARATOR = False  # True para dividir también por artículos


# ===== EXTRAER TEXTO DEL PDF =====
def extract_text_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text


# ===== LIMPIEZA BÁSICA =====
def clean_text(text):
    # Quita saltos de línea múltiples y espacios extra
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    return text


# ===== ELIMINAR PIES DE PÁGINA =====
def eliminar_pies_de_pagina(texto_completo, frase_clave_pie):
    # Dividimos todo el texto en una lista de líneas.
    lineas = texto_completo.splitlines()

    # Usamos una "list comprehension" (una forma muy 'pythónica' y eficiente)
    # para construir una nueva lista que solo incluye las líneas que NO contienen la frase clave.
    lineas_limpias = [linea for linea in lineas if frase_clave_pie not in linea]

    # Unimos las líneas limpias de nuevo en un solo bloque de texto.
    return '\n'.join(lineas_limpias)


# ===== DIVISIÓN EN CHUNKS =====
def chunk_text(text, chunk_size=1000, overlap=150):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        # Ajusta el corte al final de una oración si es posible
        if end < len(text):
            # Busca el último punto/cierre antes de 'end'
            period_pos = text.rfind('.', start, end)
            if period_pos != -1 and period_pos > start + chunk_size * 0.7:
                end = period_pos + 1
        chunk = text[start:end].strip()
        chunks.append(chunk)
        start = end - overlap  # solapamiento
    return chunks


# ===== OPCIÓN: DIVISIÓN POR ARTÍCULOS =====
def split_by_articles(text):
    # Divide por la palabra "Art." (sin perderla)
    parts = re.split(r'(?=\bArt\.\s*\d+)', text)
    return [p.strip() for p in parts if p.strip()]


# ===== EJECUCIÓN =====
if __name__ == "__main__":
    raw_text = extract_text_from_pdf(PDF_PATH)
    # clean = clean_text(raw_text)

    texto_final = eliminar_pies_de_pagina(raw_text, 'LEXIS FINDER - www.lexis.com.ec')
    texto_final_2 = eliminar_pies_de_pagina(texto_final, 'LEY DE REGIMEN TRIBUTARIO INTERNO, LRTI - Página')
    clean = clean_text(texto_final_2)

    if USE_ARTICLE_SEPARATOR:
        article_sections = split_by_articles(clean)
        chunks = []
        for section in article_sections:
            if len(section) > CHUNK_SIZE:
                # Si un artículo es muy largo, subdivídelo
                chunks.extend(chunk_text(section, CHUNK_SIZE, CHUNK_OVERLAP))
            else:
                chunks.append(section)
    else:
        chunks = chunk_text(clean, CHUNK_SIZE, CHUNK_OVERLAP)

    # Guarda los chunks en un archivo de texto
    with open("chunks_output.txt", "w", encoding="utf-8") as chuncks_file:
        for i, c in enumerate(chunks, 1):
            chuncks_file.write(f"[Chunk {i}]\n{c}\n")

    print(f"Se generaron {len(chunks)} chunks.")
