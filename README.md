# Proyecto: Generación de Chunks y Embeddings de la Ley de Régimen Tributario Interno (Ecuador)

## 📘 Descripción General
Este proyecto tiene como objetivo procesar la **Ley de Régimen Tributario Interno del Ecuador (LRTI)** para generar **chunks de texto**, crear **embeddings con Google Gemini**, y almacenarlos en **Qdrant** para su posterior consulta semántica.

El flujo de trabajo permite transformar un documento PDF legal extenso en una base vectorial consultable, optimizando la recuperación de información mediante **embeddings semánticos** y **búsqueda por similitud**.

---

## 🧩 Estructura del Proyecto

```
sri_lrti_chunker/
│
├── sri_lrti/
│   └── 001-LEY DE REGIMEN TRIBUTARIO INTERNO, LRTI.pdf
│
├── pdf2txt.py
├── embedding.py
└── query.py
```

---

## ⚙️ Archivos Principales

### 🧾 `pdf2txt.py`
**Objetivo:** Extraer texto de un PDF, limpiarlo y dividirlo en chunks para su posterior procesamiento.

#### Funcionalidad:
1. Abre el archivo PDF de la LRTI.  
2. Extrae el texto de cada página.  
3. Limpia el texto eliminando saltos de línea y espacios innecesarios.  
4. Divide el texto en **chunks** de tamaño manejable, con solapamiento configurable.  
5. Guarda los chunks en un archivo `chunks_output.txt` para uso posterior.

#### Dependencias:
```bash
pip install PyPDF2 tqdm
```

#### Ejecución:
```bash
python pdf2txt.py
```

---

### 🔮 `embedding.py`
**Objetivo:** Transformar chunks de texto en embeddings usando **Google Gemini** y subirlos a **Qdrant**.

#### Funcionalidad:
1. Lee chunks desde `chunks_output.txt`.  
2. Genera embeddings con `text-embedding-004` vía **google-genai**.  
3. Sube los embeddings a Qdrant como puntos (`id`, `vector`, `payload`) mediante solicitudes HTTP PUT.  

#### Requisitos:
```bash
pip install google-genai requests tqdm
```

#### Variables de entorno necesarias:
```bash
export GOOGLE_API_KEY="tu_api_key_de_Google"
export QDRANT_URL="http://localhost:6333"
```

#### Ejecución:
```bash
python embedding.py
```

---

### 💬 `query.py`
**Objetivo:** Hacer consultas sobre la Ley de Régimen Interno.

#### Funcionalidad:
1. El usuario ingresa una pregunta.  
2. Se genera un embedding con Google Gemini (`text-embedding-004`).  
3. Se consulta Qdrant para obtener los **chunks más relevantes**.  
4. Se construye un contexto a partir de los resultados.  
5. Se envía la pregunta y el contexto al modelo **DeepSeek** para obtener una respuesta final.  
6. Se muestra la respuesta al usuario en **streaming**.

#### Ejecución:
```bash
python query.py
```

---

## 🧠 Flujo de Trabajo General

```mermaid
flowchart TD
    A[PDF LRTI] --> B[pdf2txt.py]
    B --> C[chunks_output.txt]
    C --> D[embedding.py]
    D --> E[Qdrant Vector DB]
    F[query.py] --> G[Pregunta del Usuario]
    G --> H[Embedding con Gemini]
    H --> I[Consulta a Qdrant]
    I --> J[Contexto Relevante]
    J --> K[DeepSeek]
    K --> L[Respuesta al Usuario]
```

---

## 💡 Requisitos Generales

```bash
pip install google-genai requests tqdm PyPDF2
```

Asegúrate de tener **Qdrant** corriendo localmente o en la nube (Docker o servicio remoto).

---

## 📚 Créditos y Autoría

**Autor:** Ángel Amores  
**Lenguaje:** Python  
**Base de Datos Vectorial:** Qdrant  
**Modelos AI:** Google Gemini y DeepSeek  
**Propósito:** Procesamiento legal inteligente basado en IA

---

## 🧾 Licencia

Este proyecto está licenciado bajo la **MIT License**.  
Puedes usarlo, modificarlo y distribuirlo libremente, citando al autor.
