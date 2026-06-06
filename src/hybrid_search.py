import pickle
from pathlib import Path
from typing import List, Dict
from concurrent.futures import ThreadPoolExecutor

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from pydantic import BaseModel, Field
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


CURRENT_DIR = Path(__file__).resolve().parent
DATA_DIR = (CURRENT_DIR / ".." / "data").resolve()
DB_DIR = (CURRENT_DIR / ".." / "chroma_db").resolve()
BM25_PATH = DB_DIR / "bm25_retriever.pkl"

class QueryExpansionSchema(BaseModel):
    queries: List[str] = Field(
        description="A list containing exactly 3 distinct, alternative technical variations of the original user query."
    )

class RewrittenQuerySchema(BaseModel):
    standalone_query: str = Field(
        description="The fully reformulated standalone technical question incorporating relevant context from the chat history. Contains absolutely no conversational filler."
    )

class RerankIndicesSchema(BaseModel):
    best_chunk_indices: list[int] = Field(
        description="A list of integers representing the indices of the top 3 most relevant chunks, ordered by technical accuracy."
    )

class ProtocolRAGEngine:
    def __init__(self):
        self.llm = ChatOllama(model="llama3", temperature=0.1)
        self.sessions: Dict[str, List[Dict[str.str]]] = {}
        
        embeddings = OllamaEmbeddings(model="nomic-embed-text")
        self.dense_vectorstore = Chroma(persist_directory=str(DB_DIR), embedding_function=embeddings)
        self.dense_retriever = self.dense_vectorstore.as_retriever(search_kwargs={"k": 15})
        
        if not BM25_PATH.exists():
            raise FileNotFoundError("Run your storage script to create the BM25 index file first.")
        with open(BM25_PATH, "rb") as f:
            self.sparse_retriever = pickle.load(f)
        self.sparse_retriever.k = 15

        self.hybrid_ensemble = EnsembleRetriever(
            retrievers=[self.dense_retriever, self.sparse_retriever], 
            weights=[0.5, 0.5]
        )
        #initialize cross_encoder reranker
        self.reranker_model_name = "BAAI/bge-reranker-base"
        self.rerank_tokenizer = AutoTokenizer.from_pretrained(self.reranker_model_name)
        self.rerank_model = AutoModelForSequenceClassification.from_pretrained(self.reranker_model_name)
        self.rerank_model.eval()

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.rerank_model.to(self.device)

    def get_history(self, session_id = str) -> List[Dict[str,str]]:
        if session_id not in self.sessions:
            self.sessions[session_id] = []
        return self.sessions[session_id]
    
    def clear_session(self, session_id: str):
        if session_id in self.sessions:
            self.sessions[session_id] = []

    def rewrite_query_with_history(self, user_query: str, chat_history: List[Dict[str, str]]) -> str:
        """
        Analyzes chat history and the latest query, resolving pronouns into a 
        clean standalone question using structured outputs to prevent conversational leakage.
        """
        if not chat_history:
            return user_query # First turn, no history to evaluate

        formatted_history = "".join([f"{t['role'].upper()}: {t['content']}\n" for t in chat_history])

        rewrite_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a precise technical query reformulation engine.\n"
                    "Review the provided chat history and the latest follow-up question.\n"
                    "Your single task is to rewrite the follow-up question into a completely standalone, independent question.\n"
                    "Ensure all pronouns (like 'it', 'this', 'they') are replaced with the specific protocol names, states, or fields from the history."),
            ("human", "Chat History:\n{history}\n\nFollow-up Question: {query}")
        ])
        
        # Enforce strict structured output JSON tracking
        structured_rewriter = self.llm.with_structured_output(RewrittenQuerySchema)
        try:
            result = (rewrite_prompt | structured_rewriter).invoke({"history": formatted_history, "query": user_query})
            return result.standalone_query.strip()
        except Exception:
            return user_query

    def reranker(self, query: str, chunks: list, top_n: int = 3) -> list:
        if not chunks:
            return []
        #Filter repetitive chunks
        seen = set()
        unique_chunks = []
        for doc in chunks:
            if doc.page_content not in seen:
                seen.add(doc.page_content)
                unique_chunks.append(doc)
        #pair query+chunk
        pairs = [[query, chunk.page_content] for chunk in unique_chunks]
        print(f"Executing high-speed Cross-Encoder reranking over {len(pairs)} unique chunks...")
        with torch.no_grad():
            inputs = self.rerank_tokenizer(pairs, padding=True, truncation=True, return_tensors='pt', max_length=512)
            inputs = {k: v.to(self.device) for k , v in inputs.items()}

            scores = self.rerank_model(**inputs).logits.view(-1).float().cpu().numpy()
        scored_chunks = sorted(zip(unique_chunks, scores), key=lambda x: x[1], reverse=True)
        return [chunk for chunk, score in scored_chunks[:top_n]]
    
    def execute_pipeline(self, user_query: str, session_id: str = "default") ->str:
        history = self.get_history(session_id)

        original_query = self.rewrite_query_with_history(user_query, history)
        print(f"\nOriginal Query: {original_query}")

        structured_llm = self.llm.with_structured_output(QueryExpansionSchema)
        query_generation_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a precise technical query expansion engine. Generate exactly 3 alternative variations of the question."),
            ("human", "{question}")
        ])
        try:
            structured_response = (query_generation_prompt | structured_llm).invoke({"question": original_query})
            all_queries = [original_query] + structured_response.queries
        except Exception:
            all_queries = [original_query]
        
        #Parallel concurrent retrieval threads
        with ThreadPoolExecutor(max_workers = len(all_queries)) as executor:
            all_retrieved_lists = list(executor.map(self.hybrid_ensemble.invoke, all_queries))
        
        unified_chunks = reciprocal_rank_fusion(all_retrieved_lists)
        reranked_chunks = self.reranker(original_query, unified_chunks, top_n=5)
        formatted_context = "\n\n---\n\n".join([f"[Source: {d.metadata.get('source', 'Unknown')}]\n{d.page_content}" for d in reranked_chunks])

        answer_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an expert systems engineer specializing in internet protocols.\n"
                       "Answer the user's question using only the provided context from RFC documents.\n\n"
                       "Context:\n{context}"),
            ("human", "{question}")
        ])
        
        final_response = (answer_prompt | self.llm | StrOutputParser()).invoke({
            "context": formatted_context,
            "question": user_query
        })

        #update history
        history.append({"role": "user", "content": user_query})
        history.append({"role": "assistant", "content": final_response})
        self.sessions[session_id] = history

        return final_response
    
def reciprocal_rank_fusion(results_by_query: List[List], k: int = 60):
    """
    Combines chunks retrieved by multiple variations of the query.
    Expects a list of document-lists (one document-list per query variation).
    """
    rrf_scores = {}
    
    # Iterate through each query's list of retrieved documents
    for doc_list in results_by_query:
        for rank, doc in enumerate(doc_list):
            # Use page_content as a distinct unique key to track duplicates across lists
            doc_key = doc.page_content
            if doc_key not in rrf_scores:
                rrf_scores[doc_key] = {"doc": doc, "score": 0.0}
            
            # Apply standard RRF formula
            rrf_scores[doc_key]["score"] += 1.0 / (k + (rank + 1))
            
    # Sort documents by their accumulated RRF score descending
    sorted_docs = sorted(rrf_scores.values(), key=lambda x: x["score"], reverse=True)
    
    # Return just the actual Document objects
    return [item["doc"] for item in sorted_docs]

def format_docs(docs):
    """Formats retrieved documents for the prompt context window."""
    formatted = []
    for doc in docs:
        source = doc.metadata.get('source', 'Unknown Source')
        formatted.append(f"[Source: {source}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted[:4])
