"""
Convert text to embeddings (vectors)
Using sentence-transformers (fast, free, no API limits)
"""

from sentence_transformers import SentenceTransformer

# Load embedding model (downloads on first run, then cached)
print("📥 Loading embedding model (first time only)...")
model = SentenceTransformer('all-MiniLM-L6-v2')
print("✅ Embedding model ready!")


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list:
    """
    Split large text into smaller chunks
    
    Args:
        text: Full text from PDF
        chunk_size: Max characters per chunk
        overlap: Characters to overlap between chunks
    
    Returns:
        List of text chunks
    """
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap
    
    return chunks


def get_embedding(text: str) -> list:
    """
    Convert text string to vector
    
    Args:
        text: Text to embed
    
    Returns:
        Vector: list of 384 numbers
    """
    embedding = model.encode(text, convert_to_tensor=False)
    return embedding.tolist()


def embed_chunks(text_chunks: list) -> list:
    """
    Convert multiple chunks to embeddings
    
    Args:
        text_chunks: List of text chunks
    
    Returns:
        List of embedded chunks
    """
    print(f"📍 Creating embeddings for {len(text_chunks)} chunks...")
    
    embedded_chunks = []
    for i, chunk in enumerate(text_chunks):
        vector = get_embedding(chunk)
        embedded_chunks.append({
            "chunk_id": i,
            "text": chunk,
            "vector": vector
        })
        print(f"   ✅ Chunk {i+1}/{len(text_chunks)} embedded")
    
    return embedded_chunks
