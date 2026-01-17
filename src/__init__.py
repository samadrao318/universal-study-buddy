"""
Universal Study Buddy - RAG Application
LangChain v1.0 + Azure OpenAI + Chroma Vector DB

Package initialization file.
Yahan se sab modules import ho sakenge.
"""

from src.config import (
    AzureConfig,
    azure_config,
    get_azure_config,
    validate_azure_config,
)
from src.loaders import UniversalLoader
from src.vector_store import VectorStoreManager
from src.rag_engine import RAGEngine

__all__ = [
    "AzureConfig",
    "azure_config",
    "get_azure_config",
    "validate_azure_config",
    "UniversalLoader",
    "VectorStoreManager",
    "RAGEngine",
]

__version__ = "1.0.0"
__author__ = "Study Buddy Team"
__description__ = "Production-Grade RAG Application with LangChain v1.0 & Azure OpenAI"