from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from openai import OpenAI
import os
from dotenv import load_dotenv

# Load .env file
load_dotenv()

# Load OpenAI key
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
client_openai = OpenAI(api_key=OPENAI_API_KEY)

# Embedding model
EMBED_MODEL = "all-mpnet-base-v2"

# Initialize ChromaDB client
client = chromadb.PersistentClient(path="./vectorstore")


def retrieve(question, top_k=4, collection_name="docs"):
    model = SentenceTransformer(EMBED_MODEL)
    q_emb = model.encode([question])[0].tolist()
    col = client.get_collection(collection_name)
    results = col.query(query_embeddings=[q_emb], n_results=top_k)
    docs = results["documents"][0]
    metadatas = results["metadatas"][0]
    scores = results.get("distances", [[]])[0]
    return list(zip(docs, metadatas, scores))


def generate_answer(question, docs):
    # Build context for the model
    context = "\n\n---\n\n".join(
        [f"Source: {m['source']} (chunk {m['chunk_id']}):\n{d}" for d, m, _ in docs]
    )
    prompt = f"""
You are a helpful assistant. Use ONLY the provided context to answer the user's question.
If the answer is not in the context, say "I don't have enough information in the uploaded documents."

Context:
{context}

Question: {question}

Answer concisely, and refer to source chunk IDs if relevant.
"""

    if OPENAI_API_KEY:
        try:
            response = client_openai.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=300,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            return f"Error while calling OpenAI API: {e}"
    else:
        return "OpenAI API key not set. Retrieved context:\n\n" + context[:4000]


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python qa.py \"your question\"")
    else:
        q = sys.argv[1]
        res = retrieve(q)
        for i, (d, m, s) in enumerate(res):
            print(f"--- Result {i} --- score:{s}\nSource:{m['source']} chunk:{m['chunk_id']}\n{d[:300]}\n")
        print("\n=== Answer ===\n")
        print(generate_answer(q, res))
