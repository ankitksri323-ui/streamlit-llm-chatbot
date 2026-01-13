import os
import tempfile
from typing import List, Optional
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document


class RAGEngine:
    """
    A RAG (Retrieval Augmented Generation) engine that handles PDF loading,
    text chunking, embedding creation, and vector store management.
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        """
        Initialize the RAG Engine.

        Parameters
        ----------
        chunk_size : int
            The size of text chunks for splitting documents.
        chunk_overlap : int
            The overlap between chunks to maintain context.
        embedding_model : str
            The HuggingFace model name for embeddings.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embedding_model = embedding_model
        self.embeddings = None
        self.vectorstore = None
        self._initialize_embeddings()

    def _initialize_embeddings(self) -> None:
        """Initialize the HuggingFace embeddings model."""
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.embedding_model,
            model_kwargs={"device": "cpu"},
        )

    def load_pdf(self, file_path: str) -> List[Document]:
        """
        Load a PDF file and extract text.

        Parameters
        ----------
        file_path : str
            Path to the PDF file.

        Returns
        -------
        List[Document]
            List of Document objects containing the PDF content.
        """
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        return documents

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into smaller chunks.

        Parameters
        ----------
        documents : List[Document]
            List of Document objects to split.

        Returns
        -------
        List[Document]
            List of chunked Document objects.
        """
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
        )
        chunks = text_splitter.split_documents(documents)
        return chunks

    def create_vectorstore(self, documents: List[Document]) -> None:
        """
        Create a FAISS vector store from documents.

        Parameters
        ----------
        documents : List[Document]
            List of Document objects to embed and store.
        """
        if not documents:
            raise ValueError("Cannot create vector store from empty documents list")
        
        self.vectorstore = FAISS.from_documents(
            documents=documents,
            embedding=self.embeddings,
        )

    def process_pdf(self, file_path: str) -> None:
        """
        Process a PDF file: load, split, and create vector store.

        Parameters
        ----------
        file_path : str
            Path to the PDF file to process.
        """
        # Load PDF
        documents = self.load_pdf(file_path)
        
        # Split into chunks
        chunks = self.split_documents(documents)
        
        # Create vector store
        self.create_vectorstore(chunks)

    def retrieve_context(self, query: str, k: int = 4) -> str:
        """
        Retrieve relevant context from the vector store based on a query.

        Parameters
        ----------
        query : str
            The user's query/question.
        k : int
            Number of relevant chunks to retrieve.

        Returns
        -------
        str
            Retrieved context as a formatted string, or empty string if no vectorstore exists.
        """
        if self.vectorstore is None:
            return ""
        
        # Perform similarity search
        docs = self.vectorstore.similarity_search(query, k=k)
        
        # Combine retrieved documents into context
        context_parts = [doc.page_content for doc in docs]
        context = "\n\n".join(context_parts)
        
        return context

    def is_ready(self) -> bool:
        """
        Check if the RAG engine has a loaded vector store.

        Returns
        -------
        bool
            True if vector store is ready, False otherwise.
        """
        return self.vectorstore is not None
