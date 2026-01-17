"""
Vector Store management using ChromaDB and Azure OpenAI Embeddings. """

import logging
from typing import List, Optional
import time

from langchain_openai import AzureOpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.documents import Document

from src.config import get_azure_config


logger = logging.getLogger(__name__)


class VectorStoreManager:
    """ChromaDB Vector Store Manager"""

    def __init__(self):
        """Initialize Vector Store Manager"""
        self.config = get_azure_config()
        self.embeddings: Optional[AzureOpenAIEmbeddings] = None
        self.vectorstore: Optional[Chroma] = None
        self._initialize_embeddings()

    def _initialize_embeddings(self) -> bool:
        """
        Azure OpenAI Embeddings initialize.
        Returns: success status
        """
        try:
            self.embeddings = AzureOpenAIEmbeddings(
                model=self.config.embedding_deployment,
                api_version=self.config.api_version,
                azure_endpoint=self.config.endpoint,
                api_key=self.config.api_key,
                max_retries=3,
                request_timeout=30,
            )
            logger.info("✅ Azure OpenAI Embeddings initialized")
            return True
        except Exception as e:
            logger.error(f"Embeddings initialization failed: {str(e)}")
            return False

    def split_documents(
        self,
        documents: List[Document],
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> List[Document]:
        """
        Documents ko chunks mein split karo.
        Optimal for RAG: chunk_size=1000, overlap=200
        """
        try:
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                separators=["\n\n", "\n", " ", ""],
                length_function=len,
            )
            splits = splitter.split_documents(documents)
            logger.info(f"✅ Split {len(documents)} docs into {len(splits)} chunks")
            return splits
        except Exception as e:
            logger.error(f"Document splitting failed: {str(e)}")
            return []
        
    def _process_batches(self, splits: List[Document]) -> bool:
        """
        Internal function jo data ko 50-50 kar ke bhejta hai aur
        429 Errors ko handle karta hai.
        """
        BATCH_SIZE = 20
        total_chunks = len(splits)
        logger.info(f"🚀 Processing {total_chunks} chunks in batches of {BATCH_SIZE}...")

        for i in range(0, total_chunks, BATCH_SIZE):
            batch = splits[i : i + BATCH_SIZE]
            batch_num = (i // BATCH_SIZE) + 1
            
            # Retry mechanism for each batch
            for attempt in range(1, 6): # Try 5 times
                try:
                    logger.info(f"📦 Sending Batch {batch_num} ({len(batch)} chunks)...")
                    self.vectorstore.add_documents(batch)
                    
                    # Success! Thora wait karo aur agay barho
                    time.sleep(1) 
                    break 
                
                except Exception as e:
                    error_msg = str(e)
                    if "429" in error_msg or "RateLimit" in error_msg:
                        wait_time = attempt * 10 # 10s, 20s, 30s...
                        logger.warning(f"⚠️ Azure Rate Limit Hit! Waiting {wait_time}s before retry...")
                        time.sleep(wait_time)
                    else:
                        logger.error(f"❌ Batch {batch_num} Failed: {e}")
                        return False # Critical error, stop everything
        
        return True

    def create_vectorstore(
        self,
        documents: List[Document],
        collection_name: str = "rag_collection",
    ) -> bool:
        """
        Documents ko ChromaDB mein index karo.
        Returns: success status
        """
        try:
            if not self.embeddings:
                logger.error("Embeddings not initialized")
                return False

            if not documents:
                logger.warning("No documents to index")
                return False

            # Split documents
            splits = self.split_documents(documents)
            if not splits:
                return False

            # Create Chroma vector store
            self.vectorstore = Chroma.from_documents(
                documents=splits,
                embedding=self.embeddings,
                collection_name=collection_name,
            )
            
            success = self._process_batches(splits)
            
            if success:
                logger.info(f"✅ Vector store created with {len(splits)} chunks")
                return True

        except Exception as e:
            logger.error(f"Vector store creation failed: {str(e)}")
            return False

    def add_documents(self, documents: List[Document]) -> bool:
        """
        Existing vector store mein documents add karo.
        """
        try:
            if not self.vectorstore:
                logger.warning("Vector store not initialized, creating new one")
                return self.create_vectorstore(documents)

            if not documents:
                logger.warning("No documents to add")
                return False

            splits = self.split_documents(documents)
            self.vectorstore.add_documents(splits)

            logger.info(f"✅ Added {len(splits)} chunks to vector store")
            return True

        except Exception as e:
            logger.error(f"Adding documents failed: {str(e)}")
            return False
   

    def get_retriever(self, k: int = 2):
        """
        Retriever return karo for RAG chain.
        k: number of chunks to retrieve
        """
        if not self.vectorstore:
            logger.error("Vector store not initialized")
            return None

        return self.vectorstore.as_retriever(search_kwargs={"k": k})

    def search(self, query: str, k: int = 2) -> List[Document]:
        """
        Vector store mein search karo.
        Returns: relevant documents
        """
        try:
            if not self.vectorstore:
                logger.error("Vector store not initialized")
                return []

            results = self.vectorstore.similarity_search(query, k=k)
            logger.info(f"Found {len(results)} relevant documents")
            return results

        except Exception as e:
            logger.error(f"Search failed: {str(e)}")
            return []

    def clear_vectorstore(self) -> bool:
        """
        Vector store ko clear karo.
        """
        try:
            self.vectorstore = None
            logger.info("✅ Vector store cleared")
            return True
        except Exception as e:
            logger.error(f"Clearing vector store failed: {str(e)}")
            return False

    def get_vectorstore(self) -> Optional[Chroma]:
        """Get current vector store instance"""
        return self.vectorstore

    def is_initialized(self) -> bool:
        """Check if vector store is initialized"""
        return self.vectorstore is not None