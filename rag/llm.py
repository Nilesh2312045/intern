"""
Generate responses using Gemini LLM
"""

import google.generativeai as genai
from config import Config

genai.configure(api_key=Config.GEMINI_API_KEY)
model = genai.GenerativeModel("gemini-pro")


def generate_response(query: str, context_chunks: list) -> str:
    """
    Generate answer using context chunks from PDF
    
    Args:
        query: User's question
        context_chunks: Retrieved chunks from Pinecone (from PDF)
    
    Returns:
        Rephrased answer from Gemini
        
    Process:
    1. Take retrieved chunks from PDF
    2. Create prompt with question + context
    3. Send to Gemini to rephrase and explain
    4. Return the answer
    """
    
    # Extract text from chunks
    context_text = "\n\n".join([
        f"[Excerpt {i+1}]\n{chunk['text']}"
        for i, chunk in enumerate(context_chunks)
    ])
    
    # Create prompt - Gemini will rephrase the context
    prompt = f"""You are a helpful assistant. A user asked a question, and I found relevant information from a PDF.

Your job:
1. Read the information below
2. Answer the user's question clearly
3. Rephrase the information in your own words
4. Be concise and helpful

Information from PDF:
{context_text}

User Question: {query}

Answer:"""
    
    # Send to Gemini
    response = model.generate_content(prompt)
    
    return response.text
