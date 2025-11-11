Local GPT Assistant (RAG-Style System)

Overview
This project is a mini AI Assistant built using the Retrieval-Augmented Generation (RAG) approach.
It allows users to upload their own documents (TXT, PDF, CSV, DOCX) and ask questions.
The assistant answers only from the uploaded content and avoids hallucinations.

If no relevant data is found, it replies:

“I don’t know based on the provided documents.”

Features

Upload multiple document formats: .txt, .pdf, .csv, .docx

Extract and split text into chunks (~300–500 words)

Create embeddings using SentenceTransformers / OpenAI

Store vectors locally using FAISS / Chroma

Retrieve top relevant chunks and generate answers using LLM (OpenAI / Hugging Face)

Simple UI with Streamlit / FastAPI

Returns a fallback message if answer not found

Tech Stack
Component	Technology
Language	Python 3.10+
Framework	Streamlit / FastAPI
Embedding Model	SentenceTransformers (all-mpnet-base-v2) / OpenAI
Vector Database	FAISS / Chroma
Libraries	LangChain / LlamaIndex (optional)

How It Works

User uploads one or more files.

Files are converted to text and divided into chunks.

Each chunk is embedded and stored in FAISS/Chroma.

When a question is asked, top 3–5 chunks are retrieved.

LLM generates an answer using only retrieved context.

If no match is found →
“I don’t have enough information in the uploaded documents.”

Example

User Query:

“What is explained in the document about AI models?”

Response:

“The document explains that AI models learn from data using neural network techniques.”
(Source: ai_notes.pdf)

Out-of-scope Query:

“Who is the President of the USA?”
“I don’t know based on the provided documents.”

🔧 Installation
# Clone repository
git clone https://github.com/<VarshaMewada123>/local-reg.git
cd local-reg

# Install dependencies
pip install -r requirements.txt

# Run app
streamlit run app.py

Libraries Used
streamlit
faiss-cpu
sentence-transformers
openai
chromadb
langchain
pypdf2
pandas
python-docx
