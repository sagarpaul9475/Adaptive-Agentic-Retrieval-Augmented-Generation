from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

print("Creating embedding model...")

emb = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

print("Generating embedding...")

result = emb.embed_query("Hello world")

print("Success!")
print(len(result))