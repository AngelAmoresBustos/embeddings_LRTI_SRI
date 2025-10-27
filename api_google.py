from google import genai

api_key = "AIzaSyD7Do4-BnjFScGOtp6jfVYw1GOzJcReyeA"  # o usa variable de entorno GOOGLE_API_KEY
client = genai.Client(api_key=api_key)

text = "Esto es una prueba de generación de embeddings con Google Gemini"
result = client.models.embed_content(model="text-embedding-004", contents=[text])
print("Respuesta completa:")
print(result)

if hasattr(result, "embeddings"):
    print("\nVector (primeros 10 valores):")
    # print(result.embeddings)
    print(result.embeddings[0].values[:10])
else:
    print("\n⚠️ No se encontró campo 'embeddings' en la respuesta. Revisa formato del SDK o clave API.")

