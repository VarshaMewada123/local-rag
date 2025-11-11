import os
from pathlib import Path
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb
import pdfplumber
import docx
from tqdm import tqdm

EMBED_MODEL = "all-mpnet-base-v2"   # local model used by sentence-transformers
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# ✅ Correct way to initialize Chroma client (new version)
client = chromadb.PersistentClient(path="./vectorstore")

def extract_text_from_pdf(path):
    texts = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            texts.append(page.extract_text() or "")
    return "\n".join(texts)

def extract_text_from_docx(path):
    doc = docx.Document(path)
    return "\n".join([p.text for p in doc.paragraphs])

def extract_text(path):
    p = Path(path)
    if p.suffix.lower() == ".pdf":
        return extract_text_from_pdf(path)
    if p.suffix.lower() in [".docx", ".doc"]:
        return extract_text_from_docx(path)
    if p.suffix.lower() in [".txt", ".csv"]:
        return open(path, encoding="utf8", errors="ignore").read()
    return ""

def chunk_text(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    return splitter.split_text(text)

def ingest_file(filepath, collection_name="docs"):
    text = extract_text(filepath)
    if not text.strip():
        print("⚠️ No text found in:", filepath)
        return

    print(f"📄 Splitting {filepath} into chunks...")
    chunks = chunk_text(text)

    print("🔍 Creating embeddings...")
    model = SentenceTransformer(EMBED_MODEL)
    embeddings = model.encode(chunks, show_progress_bar=True)

    print("🧠 Adding to Chroma collection...")
    col = client.get_or_create_collection(name=collection_name)

    metadatas = [{"source": os.path.basename(filepath), "chunk_id": i} for i in range(len(chunks))]
    ids = [f"{os.path.basename(filepath)}_{i}" for i in range(len(chunks))]

    col.add(
        documents=chunks,
        metadatas=metadatas,
        ids=ids,
        embeddings=embeddings.tolist()
    )

    print(f"✅ Successfully ingested {filepath}!")

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python ingest.py path/to/file")
    else:
        for f in sys.argv[1:]:
            print("🚀 Ingesting:", f)
            ingest_file(f)
