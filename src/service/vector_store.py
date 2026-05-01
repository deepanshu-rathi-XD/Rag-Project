from typing import List, Dict, Any
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from src.config.session_config import SessionConfig

class VectorStore:
    def __init__(self, config: SessionConfig):
        self.config = config
        self.persist_directory = "./chroma_db"
        
        # Select embeddings
        if self.config.embedding_model == "text-embedding-3-small":
            self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        elif self.config.embedding_model == "all-MiniLM-L6-v2":
            self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        else:
            self.embeddings = OpenAIEmbeddings() # fallback

        safe_model_name = self.config.embedding_model.replace('-', '_')
        self.db = Chroma(
            collection_name=f"rag_documents_{safe_model_name}",
            embedding_function=self.embeddings,
            persist_directory=self.persist_directory,
        )

    def add_documents(self, documents: List[Document]):
        self.db.add_documents(documents)

    def query(self, query_text: str) -> List[Document]:
        return self.db.similarity_search(
            query_text,
            k=self.config.retrieval_k
        )

    async def aquery(self, query_text: str) -> List[Document]:
        return await self.db.asimilarity_search(
            query_text,
            k=self.config.retrieval_k
        )
