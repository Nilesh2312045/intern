"""
Search and store vectors in Pinecone
"""

from pinecone import Pinecone
from config import Config

# Connect to Pinecone
pc = Pinecone(api_key=Config.PINECONE_API_KEY)
index = pc.Index(Config.PINECONE_INDEX_NAME)


def store_pdf_chunks(embedded_chunks: list):
    """
    Store all PDF chunks in Pinecone
    
    Args:
        embedded_chunks: List of dicts with chunk_id, text, vector
        
    Example:
    [
        {
            "chunk_id": 0,
            "text": "AI is the simulation of...",
            "vector": [0.23, -0.12, ...]
        },
        {...}
    ]
    """
    print(f"📤 Uploading {len(embedded_chunks)} chunks to Pinecone...")
    
    vectors_to_upload = []
    
    for chunk in embedded_chunks:
        vectors_to_upload.append((
            str(chunk["chunk_id"]),           # Unique ID
            chunk["vector"],                  # The embedding vector
            {"text": chunk["text"]}           # Metadata (original text)
        ))
    
    # Upload to Pinecone in batches (Pinecone has limits)
    batch_size = 100
    for i in range(0, len(vectors_to_upload), batch_size):
        batch = vectors_to_upload[i:i+batch_size]
        index.upsert(vectors=batch)
        print(f"   ✅ Uploaded {min(i+batch_size, len(vectors_to_upload))}/{len(vectors_to_upload)} chunks")
    
    print(f"✅ All {len(embedded_chunks)} chunks stored in Pinecone!")


def search_similar(query_vector: list, top_k: int = 3) -> list:
    """
    Search for similar chunks in Pinecone
    
    Args:
        query_vector: Vector to search for
        top_k: How many results to return
    
    Returns:
        List of similar chunks with relevance scores
        
    Example output:
    [
        {"id": "0", "score": 0.95, "text": "AI is..."},
        {"id": "1", "score": 0.87, "text": "Machine learning..."},
        {"id": "2", "score": 0.82, "text": "Deep learning..."}
    ]
    """
    results = index.query(
        vector=query_vector,
        top_k=top_k,
        include_metadata=True
    )
    
    # Format results
    documents = []
    for match in results["matches"]:
        documents.append({
            "id": match["id"],
            "score": match["score"],  # 0-1 (higher = better)
            "text": match["metadata"].get("text", "")
        })
    
    return documents
