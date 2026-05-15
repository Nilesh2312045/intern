# RAG System - PDF-based Question Answering

A Retrieval-Augmented Generation (RAG) system that processes PDF documents and answers questions using embeddings and LLMs.

## Features

- **PDF Processing**: Extract and chunk PDF documents
- **Vector Embeddings**: Convert text to embeddings using sentence-transformers
- **Vector Database**: Store and retrieve embeddings using Pinecone
- **LLM Integration**: Generate answers using Google Gemini
- **Interactive Query**: Ask questions about your PDF documents

## Architecture

```
PDF File
   ↓
Extract Text (pdf_loader.py)
   ↓
Chunk Text (embedding.py)
   ↓
Create Embeddings (embedding.py)
   ↓
Store in Pinecone (vector_store.py)
   ↓
User Query
   ↓
Embed Query (embedding.py)
   ↓
Search Pinecone (vector_store.py)
   ↓
Generate Response with Gemini (llm.py)
   ↓
Return Answer
```

## Project Structure

```
rag/
├── main.py                  # Main entry point
├── config.py               # Configuration management
├── pdf_loader.py           # PDF extraction
├── embedding.py            # Text chunking and embeddings
├── vector_store.py         # Pinecone integration
├── llm.py                  # Gemini LLM integration
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variables template
└── data/                   # Folder for PDF files
    └── your-file.pdf       # Place your PDF here
```

## Setup Instructions

### 1. Clone Repository
```bash
git clone https://github.com/Nilesh2312045/intern.git
cd intern/rag
```

### 2. Create Virtual Environment
```bash
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Set Up Environment Variables

Create `.env` file in the `rag/` folder:

```env
# Pinecone Configuration
PINCONE_API_KEY=your-pinecone-api-key
PINCONE_INDEX_NAME=rag-index

# Gemini Configuration
GEMINI_API_KEY=your-gemini-api-key

# Application Settings
EMBEDDING_DIMENSION=384
TOP_K_RESULTS=5
MAX_CONTEXT_LENGTH=4000
```

**Get API Keys:**
- **Gemini**: https://makersuite.google.com/app/apikey
- **Pinecone**: https://app.pinecone.io/

### 5. Set Up Pinecone Index

1. Login to Pinecone console
2. Create Index:
   - **Name**: `rag-index`
   - **Dimensions**: `384`
   - **Metric**: `cosine`
3. Wait for creation (2-3 minutes)

### 6. Prepare PDF File

1. Create `data/` folder in `rag/` directory
2. Place your PDF file in `data/` folder
   - Example: `data/knowledge.pdf`

### 7. Run the System

```bash
python main.py
```

## Usage

Once running, the system will:

1. **Load PDF**: Extract text from your PDF file
2. **Create Chunks**: Split text into manageable pieces
3. **Generate Embeddings**: Convert chunks to vectors
4. **Store in Pinecone**: Upload vectors to database
5. **Interactive Query**: Ask questions about the PDF

### Example

```
💬 Ask a question about the PDF (or type 'exit' to quit):
> What is machine learning?

🔍 Query: What is machine learning?
📍 Converting query to vector...
🔎 Searching Pinecone for relevant information...
🤖 Generating answer with Gemini...

============================================================
💡 ANSWER:
Based on the provided document, machine learning is...

📚 SOURCES FROM PDF:

  [1] Relevance: 95%
      Machine learning is a subset of artificial intelligence...

  [2] Relevance: 87%
      It uses algorithms to learn patterns from data...
============================================================
```

## File Descriptions

### `main.py`
- Entry point of the application
- Loads and indexes PDF
- Handles user queries
- Displays results

### `config.py`
- Loads environment variables from `.env`
- Centralizes configuration
- Validates API keys

### `pdf_loader.py`
- Loads PDF from `data/` folder
- Extracts text from all pages
- Returns full document text

### `embedding.py`
- Chunks text into smaller pieces
- Creates embeddings using sentence-transformers
- Processes multiple chunks in batch

### `vector_store.py`
- Connects to Pinecone
- Stores embeddings with metadata
- Searches for similar vectors
- Returns top-k results

### `llm.py`
- Integrates with Google Gemini
- Constructs prompts with context
- Generates natural language responses

## Key Concepts

**Embeddings**: Convert text to vectors (arrays of numbers) that capture semantic meaning. Similar texts have similar embeddings.

**Vector Database**: Stores embeddings and enables fast similarity search.

**Retrieval**: Find relevant document chunks by comparing query embedding with stored embeddings.

**Augmentation**: Use retrieved documents as context for the LLM.

**Generation**: LLM reads context + query and generates answer.

## Technology Stack

- **Python 3.8+**
- **sentence-transformers**: Free, fast embeddings
- **Pinecone**: Vector database
- **Google Gemini**: LLM for answer generation
- **pdfplumber**: PDF text extraction
- **python-dotenv**: Environment variable management

## Troubleshooting

### PDF not found
- Make sure `data/` folder exists
- Place your PDF in `data/` folder
- Check file has `.pdf` extension

### Pinecone errors
- Verify API key in `.env`
- Check index is created with 384 dimensions
- Ensure index name matches in `.env`

### Gemini API errors
- Verify API key is correct
- Check API has embedContent permission
- Ensure quota is not exceeded

## Future Enhancements

- [ ] Support for multiple PDFs
- [ ] Web interface (FastAPI/Streamlit)
- [ ] Document management (upload/delete)
- [ ] Query history
- [ ] Performance metrics
- [ ] Custom embeddings models
- [ ] Caching for common queries

## License

MIT

## Author

Nilesh
