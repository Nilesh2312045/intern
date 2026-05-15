"""
Simple RAG System for ONE PDF
Using Pinecone vector database
"""

from pdf_loader import load_pdf_from_data_folder
from embedding import chunk_text, embed_chunks, get_embedding
from vector_store import store_pdf_chunks, search_similar
from llm import generate_response
from config import Config

Config.validate()  # Check API keys are set

# Global variable to track if PDF is loaded
pdf_loaded = False


def load_and_index_pdf():
    """
    ONE-TIME operation: Load PDF, chunk it, embed it, store in Pinecone
    """
    global pdf_loaded
    
    print("\n" + "="*60)
    print("🚀 INITIALIZING RAG SYSTEM - LOADING PDF")
    print("="*60)
    
    try:
        # Step 1: Load PDF from data folder
        print("\n[1/4] Loading PDF...")
        pdf_text = load_pdf_from_data_folder()
        
        # Step 2: Split into chunks
        print("\n[2/4] Splitting PDF into chunks...")
        chunks = chunk_text(pdf_text, chunk_size=500, overlap=50)
        print(f"✅ Created {len(chunks)} chunks from PDF")
        
        # Step 3: Create embeddings for each chunk
        print("\n[3/4] Creating embeddings...")
        embedded_chunks = embed_chunks(chunks)
        
        # Step 4: Store in Pinecone
        print("\n[4/4] Storing in Pinecone...")
        store_pdf_chunks(embedded_chunks)
        
        pdf_loaded = True
        print("\n✅ PDF fully loaded and indexed! Ready for queries.")
        print("="*60 + "\n")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Common issues:")
        print("  - Pinecone index not created yet")
        print("  - Wrong API key in .env")
        print("  - No PDF file in data/ folder")
        return False
    
    return True


def query_rag(user_query: str, top_k: int = 3) -> dict:
    """
    Answer a user query using the PDF stored in Pinecone
    
    Flow:
    1. Convert query to vector
    2. Search Pinecone for similar chunks
    3. Send chunks + query to Gemini
    4. Gemini rephrases and answers
    5. Return answer + sources
    """
    
    if not pdf_loaded:
        return {
            "query": user_query,
            "answer": "❌ PDF not loaded. Run load_and_index_pdf() first.",
            "sources": []
        }
    
    print(f"\n🔍 Query: {user_query}")
    
    try:
        # Step 1: Convert query to vector
        print("📍 Converting query to vector...")
        query_vector = get_embedding(user_query)
        
        # Step 2: Search Pinecone for similar chunks
        print("🔎 Searching Pinecone for relevant information...")
        similar_chunks = search_similar(query_vector, top_k=top_k)
        
        if not similar_chunks:
            return {
                "query": user_query,
                "answer": "❌ No relevant information found in PDF",
                "sources": []
            }
        
        # Step 3: Generate answer with Gemini
        print("🤖 Generating answer with Gemini...")
        answer = generate_response(user_query, similar_chunks)
        
        # Step 4: Format response
        return {
            "query": user_query,
            "answer": answer,
            "sources": [
                {
                    "relevance": f"{chunk['score']:.0%}",
                    "excerpt": chunk["text"][:150] + "..."
                }
                for chunk in similar_chunks
            ]
        }
    
    except Exception as e:
        return {
            "query": user_query,
            "answer": f"❌ Error: {str(e)}",
            "sources": []
        }


def main():
    """Main program"""
    
    # Step 1: Load and index PDF (do this ONCE)
    if not load_and_index_pdf():
        return
    
    # Step 2: Ask queries
    while True:
        print("\n" + "-"*60)
        user_input = input("💬 Ask a question about the PDF (or type 'exit' to quit):\n> ").strip()
        
        if user_input.lower() == "exit":
            print("\n👋 Goodbye!")
            break
        
        if not user_input:
            print("❌ Please enter a question")
            continue
        
        # Query the RAG system
        result = query_rag(user_input, top_k=3)
        
        # Display results
        print("\n" + "="*60)
        print(f"💡 ANSWER:\n{result['answer']}")
        print("\n📚 SOURCES FROM PDF:")
        for i, source in enumerate(result['sources'], 1):
            print(f"\n  [{i}] Relevance: {source['relevance']}")
            print(f"      {source['excerpt']}")
        print("="*60)


if __name__ == "__main__":
    main()
