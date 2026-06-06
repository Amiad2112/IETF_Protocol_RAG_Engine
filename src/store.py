import os
import pickle
from pathlib import Path
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever

from ingest import chunk_documents

CURR = Path(__file__).resolve().parent
DB_DIR = (CURR / ".." / "chroma_db").resolve()
BM25_PATH = (CURR/ ".." / "chroma_db" / "bm25_retriever.pkl").resolve()
datapath = "/Users/ananya/Documents/RAG/data"

def set_vector_store():
    chunks = chunk_documents(datapath, chunk_size=2000, overlap=400)
    if not chunks:
        print("No documents found.")
        return None
    DB_DIR.mkdir(parents=True, exist_ok=True)
    #initialize embedding model
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    #initialize chroma db and save dense
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(DB_DIR)
    )
    #save sparse (BM25)
    sparse_retriever = BM25Retriever.from_documents(chunks)
    sparse_retriever.k = 3
    with open(BM25_PATH, "wb") as f:
        pickle.dump(sparse_retriever, f)

if __name__ == "__main__":
    db=set_vector_store()