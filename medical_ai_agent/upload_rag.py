"""
AIIMS RAG Upload Script

This script reads AIIMS medical PDFs, splits them into chunks, and uploads them 
to PostgreSQL with pgvector extension for semantic search.

Usage:
    python upload_rag.py <path_to_pdf>
    python upload_rag.py aiims_hypoglycemia_protocol.pdf
    
For batch processing:
    python upload_rag.py --batch <directory_path>
"""

import asyncio
import sys
import os
from pathlib import Path
from typing import List
import logging

from langchain_google_vertexai import VertexAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_cloud_sql_pg import PostgresEngine, PostgresVectorStore
from langchain_core.documents import Document

from medical_ai_agent.config import (
    PROJECT_ID, REGION, INSTANCE, DB_NAME, DB_USER, DB_PASSWORD,
    TABLE_NAME, VECTOR_SIZE, CHUNK_SIZE, CHUNK_OVERLAP,
    EMBEDDING_MODEL, BATCH_SIZE
)

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class RAGUploader:
    """Handles uploading medical PDFs to PostgreSQL vector store."""
    
    def __init__(self):
        self.engine = None
        self.vectorstore = None
        self.embeddings = None
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            length_function=len,
            is_separator_regex=False,
        )
    
    async def initialize(self):
        """Initialize database connection and vector store."""
        logger.info("Initializing connection to PostgreSQL...")
        
        # Initialize the PostgreSQL Engine
        self.engine = await PostgresEngine.afrom_instance(
            project_id=PROJECT_ID,
            region=REGION,
            instance=INSTANCE,
            database=DB_NAME,
            user=DB_USER,
            password=DB_PASSWORD
        )
        
        logger.info("Connection established.")
        
        # Initialize embeddings
        logger.info(f"Initializing embeddings with model: {EMBEDDING_MODEL}")
        self.embeddings = VertexAIEmbeddings(model_name=EMBEDDING_MODEL)
        
        # Initialize or create the vector store table
        logger.info(f"Setting up vector store table: {TABLE_NAME}")
        await self.engine.ainit_vectorstore_table(
            table_name=TABLE_NAME,
            vector_size=VECTOR_SIZE,
        )
        
        # Create vector store instance
        self.vectorstore = await PostgresVectorStore.create(
            engine=self.engine,
            embedding_service=self.embeddings,
            table_name=TABLE_NAME,
        )
        
        logger.info("Vector store initialized successfully.")
    
    async def load_and_split_pdf(self, pdf_path: str) -> List[Document]:
        """Load a PDF and split it into chunks."""
        logger.info(f"Loading PDF: {pdf_path}")
        
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        # Load PDF
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()
        
        logger.info(f"Loaded {len(docs)} pages from PDF.")
        
        # Split into chunks
        splits = self.text_splitter.split_documents(docs)
        
        logger.info(f"Split into {len(splits)} chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
        
        # Add metadata
        pdf_name = Path(pdf_path).name
        for split in splits:
            split.metadata["source_file"] = pdf_name
            split.metadata["guideline_type"] = "AIIMS"
        
        return splits
    
    async def upload_documents(self, documents: List[Document]):
        """Upload documents to vector store in batches."""
        total_docs = len(documents)
        logger.info(f"Uploading {total_docs} documents in batches of {BATCH_SIZE}...")
        
        # Upload in batches to avoid overwhelming db-f1-micro
        for i in range(0, total_docs, BATCH_SIZE):
            batch = documents[i:i + BATCH_SIZE]
            batch_num = i // BATCH_SIZE + 1
            total_batches = (total_docs + BATCH_SIZE - 1) // BATCH_SIZE
            
            logger.info(f"Uploading batch {batch_num}/{total_batches} ({len(batch)} documents)...")
            await self.vectorstore.aadd_documents(batch)
            
            # Small delay to avoid overwhelming the instance
            if i + BATCH_SIZE < total_docs:
                await asyncio.sleep(0.5)
        
        logger.info(f"✓ Successfully uploaded {total_docs} chunks to {INSTANCE}")
    
    async def upload_pdf(self, pdf_path: str) -> int:
        """Main method to upload a single PDF. Returns number of chunks uploaded."""
        splits = await self.load_and_split_pdf(pdf_path)
        await self.upload_documents(splits)
        return len(splits)
    
    async def upload_directory(self, directory_path: str):
        """Upload all PDFs in a directory."""
        pdf_files = list(Path(directory_path).glob("*.pdf"))
        
        if not pdf_files:
            logger.warning(f"No PDF files found in {directory_path}")
            return
        
        logger.info(f"Found {len(pdf_files)} PDF files in directory.")
        
        for pdf_file in pdf_files:
            try:
                await self.upload_pdf(str(pdf_file))
            except Exception as e:
                logger.error(f"Failed to upload {pdf_file}: {e}")
                continue
    
    async def get_document_count(self) -> int:
        """Get the total number of documents in the vector store."""
        try:
            async with self.engine.connect() as conn:
                from sqlalchemy import text
                result = await conn.execute(
                    text(f"SELECT COUNT(*) FROM {TABLE_NAME}")
                )
                row = result.fetchone()
                return row[0] if row else 0
        except Exception as e:
            logger.error(f"Failed to get document count: {e}")
            return 0
    
    async def similarity_search(self, query: str, k: int = 3) -> List[Document]:
        """
        Perform similarity search on the vector store.
        
        Args:
            query: Search query
            k: Number of results to return
            
        Returns:
            List of relevant documents
        """
        try:
            results = await self.vectorstore.asimilarity_search(query, k=k)
            return results
        except Exception as e:
            logger.error(f"Similarity search failed: {e}")
            return []
    
    async def close(self):
        """Close database connections."""
        if self.engine:
            # Close engine connections if needed
            logger.info("Closing connections...")


async def main():
    """Main entry point for the upload script."""
    if len(sys.argv) < 2:
        print("Usage: python upload_rag.py <path_to_pdf>")
        print("       python upload_rag.py --batch <directory_path>")
        sys.exit(1)
    
    uploader = RAGUploader()
    
    try:
        # Initialize connection
        await uploader.initialize()
        
        # Check if batch mode
        if sys.argv[1] == "--batch":
            if len(sys.argv) < 3:
                print("Please provide directory path for batch upload.")
                sys.exit(1)
            directory_path = sys.argv[2]
            await uploader.upload_directory(directory_path)
        else:
            # Single file upload
            pdf_path = sys.argv[1]
            await uploader.upload_pdf(pdf_path)
        
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        raise
    finally:
        await uploader.close()


if __name__ == "__main__":
    asyncio.run(main())
