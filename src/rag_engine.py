import os
import requests
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Directory to store the vector database
PERSIST_DIRECTORY = "./data/chroma_db"

class RAGEngine:
    def __init__(self, model_name="llama3", embedding_model="nomic-embed-text"):
        self.model_name = model_name
        self.embedding_model = embedding_model
        
        # Initialize Embeddings
        # Ensure user has pulled this model: `ollama pull nomic-embed-text`
        self.embeddings = OllamaEmbeddings(model=embedding_model)
        
        # Initialize Vector Store
        self.vector_store = Chroma(
            persist_directory=PERSIST_DIRECTORY,
            embedding_function=self.embeddings,
            collection_name="scholarship_rag"
        )
        
        # Initialize LLM
        self.llm = ChatOllama(model=model_name)

    def ingest_documents(self, documents: list[Document]):
        """
        Splits documents and adds them to the vector store.
        """
        try:
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
                add_start_index=True
            )
            splits = text_splitter.split_documents(documents)
            
            if splits:
                self.vector_store.add_documents(documents=splits)
                return len(splits)
            return 0
        except Exception as e:
            raise Exception(f"Error during ingestion (Ollama 503 usually means model is missing): {str(e)}")

    def search(self, query: str, k: int = 5):
        """
        Performs semantic search and returns ranked results.
        """
        try:
            # similarity_search_with_relevance_scores or similarity_search_with_score
            results = self.vector_store.similarity_search_with_score(query, k=k)
            
            # Format results
            formatted_results = []
            for doc, score in results:
                formatted_results.append({
                    "content": doc.page_content,
                    "source": doc.metadata.get("source", "Unknown"),
                    "title": doc.metadata.get("title", "No Title"),
                    "score": score # For Chroma L2, lower is closer.
                })
            return formatted_results
        except Exception as e:
            error_msg = str(e)
            if "503" in error_msg:
                 raise Exception(f"Ollama Service Unavailable (503). Please run 'ollama pull {self.embedding_model}' in your terminal.")
            raise e

    def generate_answer(self, query: str, context_docs: list[dict]):
        """
        Generates an answer using the LLM based on the retrieved context.
        """
        try:
            context_text = "\n\n".join([f"Source: {d['source']}\nContent: {d['content']}" for d in context_docs])
            
            prompt = ChatPromptTemplate.from_template("""
            You are a helpful assistant for university scholarships and study guides.
            Answer the question based only on the following context:

            {context}

            Question: {question}
            
            If the answer is not in the context, say you don't know.
            """)
            
            chain = prompt | self.llm | StrOutputParser()
            
            return chain.invoke({"context": context_text, "question": query})
        except Exception as e:
             if "503" in str(e):
                 return f"Error: Ollama model '{self.model_name}' not found. Please run 'ollama pull {self.model_name}'."
             return f"Error generating answer: {e}"

    def clear_database(self):
        """
        Clears the vector database.
        """
        self.vector_store.delete_collection()
