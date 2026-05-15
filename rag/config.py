"""
Configuration module - loads environment variables safely
"""

import os
from dotenv import load_dotenv

# Load variables from .env file
load_dotenv()


class Config:
    """
    Centralized configuration class
    
    Why? All settings in one place - easy to change without editing code
    """
    
    # ============ API Keys (from .env) ============
    PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    
    # ============ Pinecone Settings ============
    PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "rag-index")
    
    # ============ Embedding Settings ============
    EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "384"))
    # Why 384? That's the dimension of sentence-transformers embeddings
    
    # ============ Retrieval Settings ============
    TOP_K_RESULTS = int(os.getenv("TOP_K_RESULTS", "5"))
    # How many similar documents to retrieve (higher = more context)
    
    MAX_CONTEXT_LENGTH = int(os.getenv("MAX_CONTEXT_LENGTH", "4000"))
    # Maximum tokens to include in context (Gemini has limits)
    
    # ============ Validation ============
    @staticmethod
    def validate():
        """Check if required keys are set"""
        if not Config.PINECONE_API_KEY:
            raise ValueError("❌ PINECONE_API_KEY not set in .env")
        if not Config.GEMINI_API_KEY:
            raise ValueError("❌ GEMINI_API_KEY not set in .env")
        print("✅ Configuration validated successfully!")
