import os
from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(data_path: str, chunk_size = 1500, overlap = 150):
    """
    Loads .txt files from data directory and recursively chunks them.
    """
   # if not data_path.exists():
    #    raise FileNotFoundError(f"The directory {data_path} does not exist.")
    
    loader = DirectoryLoader(
        str(data_path),
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}
    )

    print("Loading Documents...")
    raw_docs = loader.load()
    print(f"Successfully loaded {len(raw_docs)} documents")

    #Splitting into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = chunk_size,
        chunk_overlap = overlap,
        length_function = len,
        separators = ["\n\n", "\n", " ", ""]
    )
    print("Chunking...")
    chunks = text_splitter.split_documents(raw_docs)
    print(f"Created {len(chunks)} chunks from the original documents.")

    return chunks

if __name__ == "__main__":
    datapath = "/Users/ananya/Documents/RAG/data"
    chunks = chunk_documents(datapath)
    if chunks:
        print("\n--- Sample Chunk Metadata ---")
        print(chunks[0].metadata)
        print("\n--- Sample Chunk Content ---")
        print(chunks[0].page_content)

