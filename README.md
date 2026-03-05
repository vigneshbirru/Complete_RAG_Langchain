# Complete RAG LangChain 🚀

A comprehensive **Retrieval-Augmented Generation (RAG)** pipeline built with LangChain that enables intelligent document processing, embeddings generation, and vector-based retrieval systems.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Prerequisites](#prerequisites)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Architecture](#architecture)
- [Data Flow](#data-flow)
- [API Reference](#api-reference)
- [Examples](#examples)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Overview

Complete RAG LangChain is an end-to-end solution for building production-ready Retrieval-Augmented Generation systems. It handles the complete pipeline from raw document ingestion to intelligent retrieval, making it easy to build AI applications that can reference and reason over your own documents.

**Key Use Cases:**
- Document-based Q&A systems
- Intelligent search engines
- Knowledge base automation
- AI chatbots with document context
- Content analysis and summarization

## ✨ Features

### Document Processing
- **Multi-format PDF Support**: Load PDFs using PyPDF and PyMuPDF loaders
- **Batch Processing**: Process multiple PDF files recursively from directories
- **Metadata Management**: Automatic source tracking and file metadata
- **Error Handling**: Robust error handling with detailed logging

### Text Processing
- **Smart Chunking**: RecursiveCharacterTextSplitter with configurable chunk sizes and overlap
- **Multiple Separators**: Intelligent splitting using hierarchical separators (paragraphs → sentences → words → characters)
- **Metadata Preservation**: Maintains document metadata through processing pipeline

### Embedding & Vector Storage
- **Sentence Transformers**: State-of-the-art embeddings using `all-MiniLM-L6-v2` model
- **ChromaDB Integration**: Persistent vector storage with SQLite backend
- **FAISS Support**: Fast similarity search capabilities (optional)
- **Cosine Similarity**: Advanced document similarity matching

### RAG Pipeline
- **End-to-End Processing**: From PDFs to queryable vector database
- **Flexible Configuration**: Customizable parameters for all processing stages
- **Type Safety**: Full type hints for better IDE support and error detection

## 📦 Prerequisites

- **Python**: 3.11 or higher
- **pip** or **uv** package manager
- **Virtual Environment**: Recommended (venv or conda)
- **Storage**: ~500MB for dependencies and vector store

## 📁 Project Structure

```
Complete_RAG_Langchain/
├── data/
│   ├── pdf/                          # Input PDF files
│   ├── text_files/                   # Processed text documents
│   │   ├── machine_learning.txt
│   │   └── python_intro.txt
│   └── vector_store/                 # ChromaDB storage
│       ├── chroma.sqlite3           # Vector database
│       └── 7115ee85-f1e9-49ea.../   # Embeddings index
├── notebook/
│   ├── document.ipynb                # Document processing notebook
│   └── pdf_loader.ipynb              # PDF loading examples
├── src/                              # Source code (extensible)
├── main.py                           # Main entry point
├── pdf_loader.py                     # PDF processing & RAG pipeline
├── requirements.txt                  # Python dependencies
├── pyproject.toml                    # Project configuration
├── .env                              # Environment variables (Git ignored)
├── .python-version                   # Python version specification
└── README.md                         # This file
```

## 🔧 Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
cd Complete_RAG_Langchain
```

### 2. Create Virtual Environment

**Using venv:**
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
source .venv/bin/activate  # macOS/Linux
```

**Using conda:**
```bash
conda create -n rag-langchain python=3.11
conda activate rag-langchain
```

### 3. Install Dependencies

**Using pip:**
```bash
pip install -r requirements.txt
```

**Using uv (faster):**
```bash
uv pip install -r requirements.txt
```

**Using pyproject.toml:**
```bash
pip install -e .
```

### 4. Verify Installation

```bash
python main.py
# Expected output: "Hello from complete-rag-langchain!"
```

## ⚙️ Configuration

### Environment Variables

Create a `.env` file in the project root:

```env
# API Keys
GROQ_API_KEY=your_groq_api_key_here

# Model Configuration
EMBEDDING_MODEL=all-MiniLM-L6-v2
CHUNK_SIZE=1000
CHUNK_OVERLAP=200

# Vector Store
CHROMA_DB_PATH=./data/vector_store
```

### PDF Processing Configuration

In `pdf_loader.py`, customize parameters:

```python
# Chunk size and overlap
chunks = split_documents(
    all_pdf_document,
    chunk_size=1000,      # Characters per chunk
    chunk_overlap=200     # Overlap between chunks
)

# Embedding model
embedding_manager = EmbeddingManager(
    model_name="all-MiniLM-L6-v2"  # HuggingFace model
)
```

## 🚀 Usage

### Quick Start: Process PDFs and Create Vector Store

```python
from pdf_loader import (
    process_all_pdfs,
    split_documents,
    EmbeddingManager
)

# Step 1: Load all PDFs from directory
documents = process_all_pdfs("./data/pdf")

# Step 2: Split documents into chunks
chunks = split_documents(
    documents,
    chunk_size=1000,
    chunk_overlap=200
)

# Step 3: Generate embeddings
embedding_manager = EmbeddingManager()
embeddings = embedding_manager.embed_documents(chunks)

# Step 4: Store in ChromaDB
# (Implementation details in pdf_loader.py)
```

### Using Jupyter Notebooks

The project includes example notebooks:

1. **pdf_loader.ipynb**: Step-by-step PDF processing tutorial
2. **document.ipynb**: Document handling and transformation examples

Launch Jupyter:
```bash
jupyter notebook notebook/
```

## 🏗️ Architecture

### Component Overview

```
┌─────────────────────────────────────────────────────────┐
│                   INPUT LAYER                           │
│  ┌──────────┐  ┌──────────┐  ┌────────────────────┐     │
│  │  PDF     │  │ Multiple │  │ Text Files         │     │
│  │  Files   │  │ Formats  │  │ (Future Support)   │     │
└───────┼─────────────┼────────────────────┼──────────────┘
        │             │                    │
        └─────────────┴────────────────────┘
                      │
        ┌─────────────▼────────────────┐
        │   PDF PROCESSING LAYER       │
        │  PyPDFLoader/PyMuPDFLoader  │
        │  - Page extraction          │
        │  - Metadata enrichment      │
        └────────────┬────────────────┘
                     │
        ┌────────────▼─────────────────┐
        │  TEXT PROCESSING LAYER       │
        │ RecursiveCharacterSplitter   │
        │  - Chunk creation           │
        │  - Smart separators         │
        │  - Overlap management       │
        └────────────┬─────────────────┘
                     │
        ┌────────────▼─────────────────┐
        │ EMBEDDING GENERATION LAYER   │
        │ SentenceTransformer Model    │
        │  - Vector embeddings        │
        │  - Similarity computation   │
        └────────────┬─────────────────┘
                     │
        ┌────────────▼─────────────────┐
        │ VECTOR STORAGE LAYER        │
        │ ChromaDB + SQLite           │
        │  - Persistent storage       │
        │  - Fast retrieval           │
        │  - Semantic search          │
        └────────────┬─────────────────┘
                     │
        ┌────────────▼─────────────────┐
        │  RETRIEVAL & QUERY LAYER    │
        │ Cosine Similarity Search    │
        │  - Document ranking        │
        │  - Context retrieval       │
        └─────────────────────────────┘
```

## 📊 Data Flow

1. **Ingestion**: Raw PDFs loaded from `data/pdf/` directory
2. **Parsing**: PDFs extracted into text documents with metadata
3. **Chunking**: Large documents split into semantic chunks (size: 1000 chars, overlap: 200 chars)
4. **Embedding**: Text chunks converted to 384-dimensional vectors
5. **Storage**: Embeddings persisted in ChromaDB with ChromaDB SQLite backend
6. **Retrieval**: Query vectors matched against stored embeddings using cosine similarity
7. **Ranking**: Results sorted by relevance score

## 📚 API Reference

### `process_all_pdfs(pdf_directory: str) -> List[Document]`

Process all PDF files in a directory recursively.

**Parameters:**
- `pdf_directory` (str): Path to directory containing PDFs

**Returns:**
- `List[Document]`: List of LangChain Document objects

**Example:**
```python
docs = process_all_pdfs("./data/pdf")
print(f"Loaded {len(docs)} documents")
```

### `split_documents(documents: List[Document], chunk_size=1000, chunk_overlap=200) -> List[Document]`

Split documents into semantic chunks.

**Parameters:**
- `documents` (List[Document]): Documents to split
- `chunk_size` (int): Characters per chunk (default: 1000)
- `chunk_overlap` (int): Character overlap between chunks (default: 200)

**Returns:**
- `List[Document]`: List of chunked Document objects

**Example:**
```python
chunks = split_documents(docs, chunk_size=1500, chunk_overlap=300)
```

### `EmbeddingManager(model_name: str = "all-MiniLM-L6-v2")`

Manages document embeddings using SentenceTransformers.

**Methods:**

#### `__init__(model_name: str)`
Initialize with HuggingFace model.

#### `_load_model()`
Load the embedding model (automatic).

#### `embed_documents(texts: List[str]) -> np.ndarray`
Generate embeddings for multiple texts.

**Returns:**
- `np.ndarray`: Array of shape (n_documents, embedding_dim)

**Example:**
```python
em = EmbeddingManager("all-MiniLM-L6-v2")
embeddings = em.embed_documents(chunks)
```

## 📖 Examples

### Example 1: Basic RAG Pipeline

```python
from pdf_loader import process_all_pdfs, split_documents, EmbeddingManager

# Load and process
documents = process_all_pdfs("./data/pdf")
chunks = split_documents(documents, chunk_size=1000)

# Generate embeddings
embedding_manager = EmbeddingManager()
embeddings = embedding_manager.embed_documents([c.page_content for c in chunks])

print(f"Created {len(chunks)} chunks with embeddings")
```

### Example 2: Batch Processing with Error Handling

```python
from pdf_loader import process_all_pdfs

try:
    documents = process_all_pdfs("./data/pdf")
    print(f"Successfully loaded {len(documents)} documents")
except Exception as e:
    print(f"Error processing PDFs: {e}")
```

### Example 3: Custom Chunk Configuration

```python
from pdf_loader import split_documents

# Fine-grained chunks for detailed information retrieval
fine_chunks = split_documents(
    documents,
    chunk_size=500,      # Smaller chunks
    chunk_overlap=100
)

# Coarse chunks for broader context
coarse_chunks = split_documents(
    documents,
    chunk_size=2000,     # Larger chunks
    chunk_overlap=400
)
```

## 🐛 Troubleshooting

### Issue: PDF not loading

**Solution**: Ensure PDFs are in `./data/pdf/` and not corrupted.
```bash
# Verify PDF files exist
ls data/pdf/
```

### Issue: Memory error with large documents

**Solution**: Reduce chunk size or process PDFs in batches.
```python
chunks = split_documents(docs, chunk_size=500)  # Smaller chunks
```

### Issue: Slow embedding generation

**Solution**: Use a smaller embedding model or GPU acceleration.
```python
# Try smaller model
em = EmbeddingManager("all-MiniLM-L6-v2")
```

### Issue: Import errors

**Solution**: Reinstall dependencies.
```bash
pip install -r requirements.txt --force-reinstall
```

### Issue: ChromaDB persistence errors

**Solution**: Reset the vector store.
```bash
rm -rf data/vector_store/
# Re-run the pipeline
```

## 📦 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| langchain | >=1.0.8 | Core RAG framework |
| langchain-community | >=0.4.1 | Community integrations |
| langchain-core | >=1.0.7 | Core abstractions |
| pymupdf | >=1.26.6 | PDF processing (high quality) |
| pypdf | >=6.3.0 | PDF processing (pure Python) |
| sentence-transformers | >=2.2.2 | Embedding model |
| chromadb | >=0.4.26 | Vector database |
| faiss-cpu | >=1.7.4 | Similarity search (optional) |
| python-dotenv | Latest | Environment variables |
| langchain-groq | Latest | Groq LLM integration |

 

 


## 🙏 Acknowledgments

- Built with [LangChain](https://langchain.com/)
- Embeddings powered by [Hugging Face](https://huggingface.co/)
- Vector storage by [Chroma](https://www.trychroma.com/)
- Special thanks to the open-source ML community

---

**Last Updated**: March 2026  
**Status**: Active Development ✅
